"""
renAI CLI - Modern Typer-based command line interface.

This is the main CLI entry point for renAI. All functionality from the
original main.py has been migrated here.
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from renai import __version__
from renai.config import (
    PROVIDERS,
    app_settings,
    config_load_error,
    initialize_directories,
)
from renai.exceptions import ConfigurationError
from renai.logging_config import configure_logging, install_excepthook
from renai.messages import cli as msg, orchestrator as orch_msg
from renai.models.schemas import FallbackMode, ProcessingConfig
from renai.processors.orchestrator import run_evaluation_pipeline, run_pipeline
from renai.processors.setup import run_init_wizard
from renai.utils import ensure_secure_dir

# Initialize logging
configure_logging()

logger = logging.getLogger(__name__)
console = Console()

_vision_lookup_state = {"warned": False}


def _vision_support_for(model: str) -> bool | None:
    """Query the vision-capability catalog, degrading to "unknown" on failure.

    A catalog lookup failure must never crash the run or the setup wizard:
    the model is treated as unknown so callers skip (rather than fabricate) a
    vision warning. The first failure per run is logged at WARNING so users
    learn why vision guidance is silently inactive; later failures stay at
    DEBUG to avoid log spam.
    """
    from renai.utils.models_dev import is_vision_supported

    try:
        return is_vision_supported(model)
    except Exception:
        if _vision_lookup_state["warned"]:
            logger.debug("Vision capability lookup failed for %s", model, exc_info=True)
        else:
            logger.warning(
                "Vision capability catalog lookup failed for %s; treating model as unknown.",
                model,
                exc_info=True,
            )
            _vision_lookup_state["warned"] = True
        return None


# Create Typer app
app = typer.Typer(
    name="renai",
    help="AI-Powered Book Renamer and Organizer",
    add_completion=False,
)


def version_callback(value: bool):
    if value:
        console.print(msg.Info.VERSION.format(__version__))
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Annotated[  # noqa: ARG001
        bool | None,
        typer.Option(
            "--version",
            "-v",
            help="Show version and exit.",
            callback=version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """Global initializations for renAI CLI."""
    setup_environment()
    initialize_directories()


def setup_environment() -> None:
    """Setup cross-platform encoding and terminal settings."""
    if sys.platform == "win32":
        import codecs

        try:
            if sys.stdout.encoding != "utf-8":
                sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
                sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")
        except Exception as e:
            logging.getLogger(__name__).debug("stdout UTF-8 re-wrap failed: %s", e)

    try:
        from colorama import init  # type: ignore[import-untyped]

        init()
    except ImportError:
        pass


def handle_clear_cache() -> None:
    """Clear extracted text cache, metadata, and OCR debug files."""
    from renai.cache.manager import clear_all_cache
    from renai.config import CACHE_DIR

    ensure_secure_dir(CACHE_DIR)
    results = clear_all_cache(CACHE_DIR)

    # A corrupt DB reset is reported honestly (#248): it is an action taken,
    # not "already empty", even though it reclaims no counted rows.
    db_reset = results.pop("db_reset", 0)
    total = sum(results.values())
    if total > 0:
        details = ", ".join([f"{count} {ctype}" for ctype, count in results.items() if count > 0])
        console.print(msg.Info.CACHE_CLEARED.format(total, details))
    elif not db_reset:
        console.print(msg.Info.CACHE_EMPTY)
    if db_reset:
        console.print(msg.Info.CACHE_DB_RESET)


def _is_vision_catalog_available() -> bool:
    """Check models.dev catalog availability without crashing the warning panel."""
    from renai.utils.models_dev import is_catalog_available

    try:
        return is_catalog_available()
    except Exception:
        logger.warning(
            "Vision catalog availability check failed; treating catalog as unavailable.",
            exc_info=True,
        )
        return False


def display_warnings(
    mode: str,
    recursive: bool,
    config: ProcessingConfig,
    *,
    dry_run: bool = False,
) -> None:
    """Display contextual warnings to the user before processing."""
    if not app_settings.show_warnings or dry_run:
        return

    from rich.panel import Panel
    from rich.table import Table

    has_warnings = False
    table = Table.grid(padding=(0, 1))

    if mode == "rename":
        table.add_row(msg.Warn.BADGE_RENAME, msg.Warn.DESC_RENAME)
        has_warnings = True
    elif mode == "organize":
        table.add_row(msg.Warn.BADGE_ORGANIZE, msg.Warn.DESC_ORGANIZE)
        has_warnings = True

    if recursive:
        table.add_row(msg.Warn.BADGE_RECURSIVE, msg.Warn.DESC_RECURSIVE)
        has_warnings = True

    # Vision work is done by the vision model, not the text model: the guard
    # above already aborts on an unsupported vision model, so this row only
    # warns when the models.dev catalog itself could not be loaded — the one
    # case where the guard passes without verified support. A model that is
    # merely unlisted in a loaded catalog stays silent (unknown by design,
    # not unverified). The row must name the model that will actually run
    # vision, including CLI overrides.
    if config.is_vision_required:
        effective_vision_model = config.effective_vision_model
        if effective_vision_model and not _is_vision_catalog_available():
            table.add_row(
                msg.Warn.BADGE_VISION,
                msg.Warn.desc_vision_unverified(effective_vision_model),
            )
            has_warnings = True

    if not has_warnings:
        return

    console.print(
        Panel(
            table,
            title=msg.PANEL_TITLE_REVIEW,
            border_style="yellow",
            expand=False,
            padding=(1, 2),
        )
    )

    # Non-interactive runs (cron, CI, wrappers with stdin at EOF or a pipe)
    # must not be blocked by — or silently cancelled through — the prompt:
    # proceed without asking so unattended runs behave like explicit consent.
    if not sys.stdin.isatty():
        return

    try:
        console.print(msg.Prompt.PROCEED, end="")
        answer = input("")
    except (KeyboardInterrupt, EOFError):
        console.print(msg.Prompt.CANCELLED)
        # Cancelled is a failure, not success: exit non-zero (issue #257).
        # typer.Exit is an Exception (not BaseException like sys.exit), so it
        # MUST NOT be raised where a broad `except Exception` upstream could
        # swallow it and turn a deliberate cancel into an apparent crash.
        raise typer.Exit(code=1) from None
    # Only Enter or y/yes proceeds; any other answer cancels.
    if answer.strip().lower() not in ("", "y", "yes"):
        console.print(msg.Prompt.CANCELLED)
        raise typer.Exit(code=1)


# =============================================================================
# CLI Commands
# =============================================================================


def _print_process_header(root_dir: Path, mode: str, provider: str, model: str | None) -> None:
    """Print header panel information for file processing."""
    from rich.columns import Columns
    from rich.panel import Panel

    title = msg.Info.HEADER_TITLE.format(__version__)
    info_cols = [
        msg.Info.HEADER_DIR.format(escape(root_dir.name)),
        msg.Info.HEADER_MODE.format(escape(mode)),
        msg.Info.HEADER_PROVIDER.format(escape(provider), escape(model or "default")),
    ]
    console.print(
        Panel(Columns(info_cols, expand=True), title=title, border_style="cyan", padding=(0, 1))
    )


def _validate_cli_flags(root_dir: Path, fallback_mode: FallbackMode | None = None) -> None:
    """Validate directory existence and CLI inputs."""
    if not root_dir.is_dir():
        console.print(msg.Info.DIR_NOT_FOUND.format(escape(str(root_dir))))
        raise typer.Exit(code=1)

    # FallbackMode.NONE is an internal sentinel remapped to OCR by BookProcessor;
    # it must not be selectable from the command line.
    if fallback_mode == FallbackMode.NONE:
        console.print(msg.Error.FALLBACK_NONE_REJECTED)
        raise typer.Exit(code=1)


def _build_processing_config(**kwargs: Any) -> ProcessingConfig:
    """Forward raw CLI flags to the single population path.

    Kept as a thin named seam for tests/readability: all config logic lives in
    ``ProcessingConfig.from_app_settings`` — the ``exif`` -> ``add_exif_date``
    rename and every settings-derived default happen there, not here.
    """
    return ProcessingConfig.from_app_settings(**kwargs)


def check_vision_model_guard(config: ProcessingConfig) -> None:
    """Validate vision model configuration before processing starts.

    If vision operations are requested, display a clear warning/info panel
    and abort execution if a valid vision model is not configured.

    Derives everything from the built ``ProcessingConfig`` so the CLI guard
    and the pipeline share a single resolution path (``is_vision_required``,
    ``effective_vision_provider`` / ``effective_vision_model``).
    """
    if not config.is_vision_required:
        return

    # Resolution lives on the config (SSoT), so the CLI guard and the
    # pipeline can never disagree about which vision model will run.
    eff_v_model = config.effective_vision_model

    if not eff_v_model:
        _display_vision_missing_error(msg.Error.VISION_REASON_NOT_CONFIGURED)
        raise typer.Exit(code=1)

    vis_ok = _vision_support_for(eff_v_model)
    if vis_ok is False:
        _display_vision_missing_error(
            msg.Error.VISION_REASON_NOT_SUPPORTED.format(escape(eff_v_model))
        )
        raise typer.Exit(code=1)


def _display_vision_missing_error(reason: str) -> None:
    from rich.panel import Panel

    console.print(
        Panel(
            msg.Error.VISION_GUARD_BODY.format(reason),
            title=msg.Error.VISION_GUARD_TITLE,
            border_style="red",
            padding=(1, 2),
        )
    )


def _run_process_pipeline(
    config: ProcessingConfig,
    root_dir: Path,
    provider: str,
    model: str | None,
) -> None:
    """Run the processing pipeline with the CLI error mapping.

    Setup failure or any failed file maps to exit 1, user cancellation to
    exit 130 (standard SIGINT exit code) with an undo hint when files were
    already processed.
    """
    progress_tracker: dict[str, int] = {"processed": 0, "total": 0}
    try:
        results = asyncio.run(
            run_pipeline(
                root_dir=root_dir,
                provider=provider,
                model=model,
                config=config,
                progress_tracker=progress_tracker,
            )
        )
    except ConfigurationError as exc:
        console.print(msg.Error.SETUP_FAILED.format(escape(str(exc))))
        raise typer.Exit(code=1) from None
    except KeyboardInterrupt:
        processed = progress_tracker["processed"]
        total = progress_tracker["total"]
        if total > 0:
            console.print(msg.Prompt.CANCELLED_PARTIAL.format(processed, total))
        else:
            console.print(msg.Prompt.CANCELLED_EXIT)
        raise typer.Exit(code=130) from None
    # Scripting hook: the process command reports a partially failed batch via
    # a non-zero exit code; per-file reasons live in the summary failure table.
    if any(not r.success for r in results):
        raise typer.Exit(code=1)


@app.command("process")
def process_cmd(
    directory: Annotated[
        str,
        typer.Argument(
            help=msg.Help.DIRECTORY,
        ),
    ] = ".",
    mode: Annotated[
        Literal["rename", "organize", "copy", "evaluate"],
        typer.Option(
            "--mode",
            "-m",
            help=msg.Help.MODE,
        ),
    ] = "rename",
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=msg.Help.PROVIDER,
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help=msg.Help.MODEL,
        ),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers",
            "-w",
            min=1,
            max=32,
            help=msg.Help.WORKERS,
        ),
    ] = None,
    ocr_enhanced: Annotated[
        bool | None,
        typer.Option(
            "--ocr-enhanced/--no-ocr-enhanced",
            help=msg.Help.OCR_ENHANCED,
        ),
    ] = None,
    debug_ocr: Annotated[
        bool | None,
        typer.Option(
            "--debug-ocr",
            help=msg.Help.DEBUG_OCR,
        ),
    ] = None,
    use_mutool: Annotated[
        bool | None,
        typer.Option(
            "--use-mutool/--no-mutool",
            help=msg.Help.USE_MUTOOL,
        ),
    ] = None,
    mutool_path: Annotated[
        str | None,
        typer.Option(
            "--mutool-path",
            help=msg.Help.MUTOOL_PATH,
        ),
    ] = None,
    extractor: Annotated[
        str | None,
        typer.Option(
            "--extractor",
            help=msg.Help.EXTRACTOR,
        ),
    ] = None,
    text_length: Annotated[
        int | None,
        typer.Option(
            "--text-length",
            help=msg.Help.TEXT_LENGTH,
        ),
    ] = None,
    text_extraction: Annotated[
        str | None,
        typer.Option(
            "--text-extraction",
            help=msg.Help.TEXT_EXTRACTION,
        ),
    ] = None,
    extraction_pages: Annotated[
        int | None,
        typer.Option(
            "--extraction-pages",
            help=msg.Help.EXTRACTION_PAGES,
        ),
    ] = None,
    recursive: Annotated[
        bool | None,
        typer.Option(
            "--recursive/--no-recursive",
            help=msg.Help.RECURSIVE,
        ),
    ] = None,
    update_metadata: Annotated[
        bool,
        typer.Option(
            "--update-metadata",
            help=msg.Help.UPDATE_METADATA,
        ),
    ] = False,
    fallback_mode: Annotated[
        FallbackMode | None,
        typer.Option(
            "--fallback-mode",
            help=msg.Help.FALLBACK_MODE,
        ),
    ] = None,
    move_scan_failures: Annotated[
        bool | None,
        typer.Option(
            "--move-scan-failures",
            help=msg.Help.MOVE_SCAN_FAILURES,
        ),
    ] = None,
    rename_images: Annotated[
        bool | None,
        typer.Option(
            "--rename-images",
            help=msg.Help.RENAME_IMAGES,
        ),
    ] = None,
    exif: Annotated[
        bool | None,
        typer.Option(
            "--exif",
            help=msg.Help.EXIF,
        ),
    ] = None,
    benchmark: Annotated[
        bool,
        typer.Option(
            "--benchmark",
            help=msg.Help.BENCHMARK,
        ),
    ] = False,
    vision_max_pages: Annotated[
        int | None,
        typer.Option(
            "--vision-max-pages",
            help=msg.Help.VISION_MAX_PAGES,
        ),
    ] = None,
    vision_provider: Annotated[
        str | None,
        typer.Option(
            "--vision-provider",
            help=msg.Help.VISION_PROVIDER,
        ),
    ] = None,
    vision_model: Annotated[
        str | None,
        typer.Option(
            "--vision-model",
            help=msg.Help.VISION_MODEL,
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help=msg.Help.DRY_RUN,
        ),
    ] = False,
) -> None:
    """Process files in a directory."""
    # Resolve omitted CLI options from app_settings at runtime rather than
    # at import time so malformed config or post-import overrides work cleanly.
    # provider/model have no ProcessingConfig field (per-run pipeline params),
    # so they are resolved here; recursive comes from the built config below.
    resolved_provider = provider if provider is not None else app_settings.provider
    resolved_model = model if model is not None else app_settings.model

    # An invalid settings.toml must stop the run with a clear message naming the
    # offending field instead of silently continuing on factory defaults.
    if config_load_error is not None:
        console.print(
            msg.Error.SETUP_FAILED.format(
                escape(orch_msg.Error.SETTINGS_INVALID.format(config_load_error))
            )
        )
        raise typer.Exit(code=1)

    # Reject only the explicit CLI flag; settings/env "none" stays an accepted
    # internal sentinel that BookProcessor remaps to OCR.
    try:
        final_fallback = fallback_mode or FallbackMode(app_settings.fallback_mode)
    except ValueError as err:
        console.print(
            msg.Error.SETUP_FAILED.format(
                escape(orch_msg.Error.INVALID_FALLBACK_MODE.format(app_settings.fallback_mode))
            )
        )
        raise typer.Exit(code=1) from err
    root_dir = Path(directory).resolve()
    _validate_cli_flags(root_dir, fallback_mode)

    overrides: dict[str, Any] = {
        "mode": mode,
        "fallback_mode": final_fallback,
        "update_metadata": update_metadata,
        "benchmark": benchmark,
        "dry_run": dry_run,
    }
    optional_overrides = {
        "workers": workers,
        "recursive": recursive,
        "ocr_enhanced": ocr_enhanced,
        "debug_ocr": debug_ocr,
        "use_mutool": use_mutool,
        "mutool_path": mutool_path,
        "extractor": extractor,
        "text_length": text_length,
        "text_extraction": text_extraction,
        "extraction_pages": extraction_pages,
        "move_scan_failures": move_scan_failures,
        "rename_images": rename_images,
        "exif": exif,
        "vision_max_pages": vision_max_pages,
        "vision_provider": vision_provider,
        "vision_model": vision_model,
    }
    for key, val in optional_overrides.items():
        if val is not None:
            overrides[key] = val

    try:
        config = _build_processing_config(**overrides)
    except ValidationError as exc:
        first_err = exc.errors()[0] if exc.errors() else None
        if first_err:
            loc = ".".join(str(part) for part in first_err.get("loc", ()))
            detail = f"{loc}: {first_err.get('msg', str(exc))}" if loc else str(exc)
        else:
            detail = str(exc)
        console.print(msg.Error.SETUP_FAILED.format(escape(detail)))
        raise typer.Exit(code=1) from None
    except ValueError as err:
        # from_app_settings derives FallbackMode(settings.fallback_mode) eagerly,
        # so an invalid settings string can surface here (e.g. with a valid CLI
        # --fallback-mode flag overriding it) instead of in the resolution above.
        # Only label it as a fallback-mode problem when the error names it;
        # otherwise show the raw error so an unrelated ValueError isn't mislabeled.
        err_text = str(err) or repr(err)
        if "fallbackmode" in err_text.lower():
            detail = orch_msg.Error.INVALID_FALLBACK_MODE.format(app_settings.fallback_mode)
        else:
            detail = err_text
        console.print(msg.Error.SETUP_FAILED.format(escape(detail)))
        raise typer.Exit(code=1) from err

    # Check Vision Model Guard before running pipeline — now a pure function of
    # the built config, so malformed settings fail here first (accepted
    # precedence change: config validation errors precede the guard abort).
    check_vision_model_guard(config)

    _print_process_header(root_dir, mode, resolved_provider, resolved_model)
    display_warnings(mode, config.recursive, config, dry_run=dry_run)
    _run_process_pipeline(config, root_dir, resolved_provider, resolved_model)


@app.command("evaluate")
def evaluate_cmd(
    directory: Annotated[
        str | None,
        typer.Argument(
            help=msg.Help.EVAL_DIR,
        ),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help=msg.Help.EVAL_PROVIDER,
        ),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers",
            min=1,
            max=32,
            help=msg.Help.EVAL_WORKERS,
        ),
    ] = None,
) -> None:
    """Evaluate multiple models and providers."""
    resolved_workers = workers if workers is not None else app_settings.workers
    target_dir = Path(directory or ".").resolve()
    if not target_dir.is_dir():
        console.print(msg.Info.DIR_NOT_FOUND.format(escape(str(target_dir))))
        raise typer.Exit(code=1)

    try:
        asyncio.run(
            run_evaluation_pipeline(
                root_dir=target_dir,
                provider_filter=provider,
                workers=resolved_workers,
            )
        )
    except ConfigurationError as exc:
        console.print(msg.Error.SETUP_FAILED.format(escape(str(exc))))
        raise typer.Exit(code=1) from None
    except KeyboardInterrupt:
        console.print(msg.Prompt.EVAL_CANCELLED)
        # A cancelled run is a failure, not success (issue #257 convention):
        # 130 matches process-mode's SIGINT exit code.
        raise typer.Exit(code=130) from None


@app.command("providers")
def list_providers() -> None:
    """List available LLM providers."""
    table = Table(title=msg.Info.PROVIDER_TABLE_TITLE)
    table.add_column(msg.Info.COL_PROVIDER, style="cyan")
    table.add_column(msg.Info.COL_MODEL, style="green")

    for name, config in PROVIDERS.items():
        table.add_row(name, config.default_model)

    console.print(table)


@app.command("cache")
def clear_cache_cmd(
    confirm: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Clear the cache directory."""
    # Non-interactive runs proceed without prompting (see display_warnings):
    # unattended invocations must not silently cancel with exit code 0.
    if not confirm and sys.stdin.isatty():
        try:
            response = input(msg.Prompt.CACHE_CONFIRM)
        except (KeyboardInterrupt, EOFError):
            console.print(msg.Prompt.CACHE_CANCELLED)
            # A cancelled run is a failure, not success: exit non-zero.
            raise typer.Exit(code=1) from None
        # Only y/yes proceeds; any other answer cancels.
        if response.strip().lower() not in ("y", "yes"):
            console.print(msg.Prompt.CACHE_CANCELLED)
            raise typer.Exit(code=1)

    handle_clear_cache()


@app.command("init")
def init_cmd() -> None:
    """Initialize renAI setup wizard."""
    run_init_wizard()


# Preserve 'undo-last' as a backward-compatibility alias for 'undo'; it is
# hidden from --help so the two commands don't show identical descriptions.
@app.command("undo")
@app.command("undo-last", hidden=True)
def undo_cmd() -> None:
    """Undo operations from the most recent renaming or organizing run."""
    from renai.file_ops.operations import undo_last_operation

    result = undo_last_operation()
    if result.run_id is None:
        console.print(msg.Info.UNDO_NOTHING)
        return
    attempted = result.reverted + result.skipped + result.failed
    console.print(msg.Info.UNDO_RUN.format(escape(str(result.run_id)), attempted))
    if result.reverted > 0:
        console.print(msg.Info.UNDO_REVERTED.format(result.reverted))
    if result.failed > 0:
        console.print(msg.Info.UNDO_FAILED.format(result.failed))
        for reason in result.errors:
            console.print(Text.assemble(("  • ", "red"), (reason, "red")))
    if result.skipped > 0:
        console.print(msg.Info.UNDO_SKIPPED.format(result.skipped))
    if result.failed > 0:
        raise typer.Exit(code=1)


def main() -> None:
    """Main CLI entry point."""
    install_excepthook()
    app()


if __name__ == "__main__":
    main()
