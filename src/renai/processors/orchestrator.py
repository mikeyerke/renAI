"""Pipeline coordination: setup, collection, execution, and teardown.

Rendering lives in :mod:`renai.processors.terminal_ui`, benchmark mode in
:mod:`renai.processors.benchmark`, and buffered evaluation logging in
:mod:`renai.processors.evaluation_log`. This module owns only the run lifecycle
and wires those pieces together.
"""

import asyncio
import logging
import threading
import warnings
from pathlib import Path
from typing import Any, NamedTuple

from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from renai.config import (
    PROVIDERS,
    get_api_key,
    get_effective_model,
    get_image_extensions,
    load_all_eval_models,
    load_eval_models,
)
from renai.config.constants import EVAL_LOG_FILE
from renai.engines.llm import LLMCallPolicy, LLMEngine
from renai.engines.ocr import OCREngine
from renai.exceptions import ConfigurationError
from renai.file_ops.operations import undo_run_scope
from renai.logging_config import paused_console_logging
from renai.messages import orchestrator as orch_msg
from renai.models import ProcessingResult
from renai.models.schemas import FallbackMode, ProcessingConfig
from renai.processors.benchmark import run_benchmark_mode
from renai.processors.book import BookProcessor
from renai.processors.evaluation_log import EvaluationLog
from renai.processors.terminal_ui import (
    StatusDisplay,
    print_evaluation_summary,
    print_final_summary,
)
from renai.utils.rate_limiter import AsyncRateLimiter

logger = logging.getLogger(__name__)

# Single console instance shared by every rendering path; functions in the
# extracted modules receive it explicitly instead of owning their own.
console = Console()


class RunContext(NamedTuple):
    """Engines one pipeline run built.

    Construction assembles every resource exactly once, so consumers no
    longer re-discover engines by walking the processor object graph.
    Tuple-compatible: the historical ``(ocr_engine, llm_engine, processor)``
    unpacking shape keeps working, which keeps the function importable as a
    library seam. :meth:`aclose` is the owner-facing way to release the
    engines: it delegates to :func:`_close_llm_engines`, which discovers the
    text and vision engines already attached to the processor (the full set
    the run serves from). The OCR engine is deliberately not closed: it
    owns a process-wide shared pool with atexit shutdown, so per-run release
    would break concurrent runs.
    """

    ocr_engine: OCREngine
    llm_engine: LLMEngine
    processor: BookProcessor

    async def aclose(self) -> None:
        """Release the run's HTTP clients; see :func:`_close_llm_engines`."""
        await _close_llm_engines(self.processor)


async def setup_engines(
    provider: str,
    model: str | None,
    config: ProcessingConfig,
) -> RunContext:
    """Initialize the OCR engine, text LLM engine, and book processor.

    Returns a :class:`RunContext` owning the built engines; the caller
    closes the context instead of reaching back into the processor.
    """
    # Initialize OCR engine; OCR is a CPU-bound process pool with its own knob
    # (ocr_workers) so it stays independent of the async `workers` LLM limit.
    ocr_engine = OCREngine(
        enhanced=config.ocr_enhanced,
        debug=config.debug_ocr,
        use_mutool=config.use_mutool,
        mutool_path=config.mutool_path,
        silent=False,
        max_workers=config.ocr_workers,
        dpi=config.ocr_dpi,
        enhanced_dpi=config.ocr_enhanced_dpi,
        head_pages=config.ocr_head_pages,
        tail_pages=config.ocr_tail_pages,
        psm=config.ocr_psm,
        ocr_lang=config.ocr_lang,
        subprocess_timeout=config.subprocess_timeout,
    )

    # Get provider configuration
    if provider not in PROVIDERS:
        raise ConfigurationError(
            orch_msg.Error.UNKNOWN_PROVIDER.format(provider, ", ".join(sorted(PROVIDERS)))
        )

    provider_config = PROVIDERS[provider]
    api_key = get_api_key(provider)
    if not api_key:
        raise ConfigurationError(orch_msg.Error.API_KEY_MISSING.format(provider))

    # Determine model to use
    model_name = model or get_effective_model(provider)

    # Initialize Rate Limiter
    rate_limiter = AsyncRateLimiter(rpm=config.llm_rpm_limit)

    # Config-to-engine translation happens here: engines read behavioral knobs
    # from an injected LLMCallPolicy, never from the settings singleton at
    # call time.
    call_policy = LLMCallPolicy(
        max_tokens=config.llm_max_tokens,
        temperature=config.llm_temperature,
        temperature_retry=config.llm_temperature_retry,
        max_retries=config.llm_max_retries,
        refine_mode=config.refine_metadata,
        timeout=config.llm_timeout,
        transport_max_attempts=config.llm_transport_max_attempts,
        backoff_initial=config.llm_backoff_initial,
        backoff_max=config.llm_backoff_max,
    )

    # Initialize Text LLM engine
    llm_engine = LLMEngine(
        provider=provider,
        api_key=api_key,
        base_url=provider_config.base_url,
        model_name=model_name,
        rate_limiter=rate_limiter,
        call_policy=call_policy,
    )

    # Vision provider & model resolve on the config (SSoT), matching the
    # CLI guard — the pipeline can never build a different vision engine
    # than the one the guard validated.
    vision_provider = config.effective_vision_provider
    vision_model_name = config.effective_vision_model

    # Mirror the CLI's vision guard: only demand a working vision provider when
    # vision output is actually requested. Stale vision config must not break
    # text-only runs, so misconfiguration degrades silently in that case.
    vision_required = config.is_vision_required
    if vision_required and not (vision_provider and vision_model_name):
        raise ConfigurationError(orch_msg.Error.VISION_NOT_CONFIGURED)

    vision_llm_engine: LLMEngine | None = None
    if vision_provider and vision_model_name:
        if vision_provider == provider and vision_model_name == model_name:
            vision_llm_engine = llm_engine
        elif vision_provider in PROVIDERS:
            v_prov_config = PROVIDERS[vision_provider]
            v_api_key = get_api_key(vision_provider)
            if v_api_key:
                vision_rate_limiter = AsyncRateLimiter(rpm=config.llm_rpm_limit)
                vision_llm_engine = LLMEngine(
                    provider=vision_provider,
                    api_key=v_api_key,
                    base_url=v_prov_config.base_url,
                    model_name=vision_model_name,
                    rate_limiter=vision_rate_limiter,
                    call_policy=call_policy,
                )
            elif vision_required:
                raise ConfigurationError(orch_msg.Error.API_KEY_MISSING.format(vision_provider))
        elif vision_required:
            raise ConfigurationError(
                orch_msg.Error.UNKNOWN_PROVIDER.format(
                    vision_provider, ", ".join(sorted(PROVIDERS))
                )
            )

    # Initialize processor
    processor = BookProcessor(
        ocr_engine=ocr_engine,
        config=config,
        llm_engine=llm_engine,
        vision_llm_engine=vision_llm_engine,
    )

    return RunContext(ocr_engine=ocr_engine, llm_engine=llm_engine, processor=processor)


def collect_files(
    root_dir: Path,
    processor: BookProcessor,
    recursive: bool,
    rename_images: bool = False,
    stop_event: threading.Event | None = None,
) -> list[Path]:
    """Collect supported files from directory, excluding quarantine folders.

    Quarantine exclusion uses resolved-path comparison (see
    :class:`~renai.processors.text_extractor.Quarantine`), so user directories
    whose names merely contain a quarantine folder name (e.g.
    ``Needs_Scan_archive``) are still processed. The query lives on
    ``BookProcessor.quarantine_contains`` — this module never reaches into
    the extractor's internals.

    ``stop_event`` lets the awaiting task break a long walk on cancellation
    (Ctrl+C): the walk runs in a worker thread, so cancellation alone cannot
    interrupt it, and shutdown would otherwise wait for ``rglob`` to finish.
    """
    file_paths = []
    iterator = root_dir.rglob("*") if recursive else root_dir.iterdir()
    for entry in iterator:
        if stop_event is not None and stop_event.is_set():
            break
        if (
            entry.is_file()
            and (
                entry.suffix.lower() in processor.supported_extensions
                or (rename_images and entry.suffix.lower() in get_image_extensions())
            )
            and not processor.quarantine_contains(entry)
        ):
            file_paths.append(entry)
    return file_paths


async def _record_evaluation(
    eval_log: EvaluationLog,
    file_path: Path,
    result: ProcessingResult,
    processor: BookProcessor,
    provider: str,
    model: str | None,
) -> None:
    """Record one evaluation row; a logging failure must not abort the batch.

    The producing-engine identity is read explicitly — no getattr fallback:
    a processor missing the vision attributes fails into the same handler as
    any other logging failure (logged, per-file, never batch-aborting).
    """
    try:
        if result.used_vision:
            log_provider = processor.vision_provider
            log_model = processor.vision_model or "unknown"
        else:
            log_provider = provider
            log_model = model or "unknown"
        await eval_log.log(
            file_path,
            log_provider,
            log_model,
            result.metadata if result.success else None,
            error=None if result.success else result.error,
        )
    except Exception as e:
        logger.error("Failed to log evaluation result for %s: %s", file_path.name, e)
        logger.debug("Evaluation-log failure details for %s", file_path.name, exc_info=True)


async def _execute_processing_loop(
    processor: BookProcessor,
    file_paths: list[Path],
    provider: str,
    model: str | None,
    config: ProcessingConfig,
    progress_tracker: dict[str, int] | None = None,
    eval_log: EvaluationLog | None = None,
) -> list[ProcessingResult]:
    """Execute the file processing loop with real-time progress visualization."""
    owns_eval_log = eval_log is None
    if eval_log is None:
        eval_log = EvaluationLog()

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=None),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
        expand=True,
    )
    main_task = progress.add_task(orch_msg.Status.PROCESSING, total=len(file_paths))
    status_display = StatusDisplay(progress)
    semaphore = asyncio.Semaphore(config.workers)

    # KeyboardInterrupt is deliberately NOT caught here: it propagates to the
    # CLI layer, which owns the cancel message and exit code. Swallowing it
    # would make `evaluate` continue with the next model after Ctrl+C.
    #
    # Log records are paused while the display owns the terminal: per-file
    # failures log concise warnings and error lines (retry notices, failure
    # reasons), which would otherwise be written to the real stderr behind
    # Rich Live's back and garble the progress screen. Buffered records
    # replay right after the display closes, before the summary prints.
    with (
        paused_console_logging(),
        Live(
            status_display,
            console=console,
            refresh_per_second=4,
            screen=True,
        ) as live,
    ):
        if config.benchmark:
            await run_benchmark_mode(
                processor,
                file_paths,
                status_display,
                live,
                console=console,
                progress=progress,
                main_task=main_task,
                sample_count=config.benchmark_sample_count,
            )
            return []

        # Standard Mode (Rename, Organize, Evaluate)
        async def _process_task(f_path: Path) -> ProcessingResult:
            async with semaphore:
                # Status rendering is best-effort: a display failure must not
                # keep this file (or its siblings) from being processed.
                try:
                    status_display.update(orch_msg.Status.SCANNING.format(f_path.name))
                except Exception as e:
                    logger.error("Failed to update status for %s: %s", f_path.name, e)
                    logger.debug("Status update details for %s", f_path.name, exc_info=True)

                # An unexpected crash in one file must not abort the batch: the
                # worker synthesizes a failure record with the same shape as
                # BookProcessor's own catch-all, so the file still lands in the
                # summary's Failed Files table and the progress bar advances.
                # Cancellation keeps propagating (deliberate Ctrl+C semantics).
                try:
                    # BookProcessor reads every behavioral knob from self.config
                    # (populated once at setup); only file_path varies per call.
                    res = await processor.process_file(f_path)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error("Failed to process %s: %s", f_path.name, e)
                    logger.debug("Failure details for %s", f_path.name, exc_info=True)
                    res = ProcessingResult.failure(f_path.name, e)
                if config.mode == "evaluate":
                    await _record_evaluation(eval_log, f_path, res, processor, provider, model)

                # Progress bookkeeping is also best-effort. Keep the display
                # update separate from task advancement so a Rich failure
                # cannot stop the bar from advancing.
                try:
                    status_display.update(res)
                except Exception as e:
                    logger.error("Failed to update status for %s: %s", f_path.name, e)
                    logger.debug("Status update details for %s", f_path.name, exc_info=True)
                try:
                    progress.advance(main_task)
                    if progress_tracker is not None:
                        progress_tracker["processed"] = status_display.processed
                except Exception as e:
                    logger.error("Failed to update progress for %s: %s", f_path.name, e)
                    logger.debug("Progress update details for %s", f_path.name, exc_info=True)

                return res

        pending_tasks = [asyncio.ensure_future(_process_task(f)) for f in file_paths]
        try:
            return await asyncio.gather(*pending_tasks)
        finally:
            # A directly-called private loop owns its log and must not strand
            # rows below the batch threshold.
            if owns_eval_log:
                await eval_log.flush()


async def _close_llm_engines(processor: BookProcessor) -> None:
    """Release the HTTP clients of every engine the pipeline built.

    Best-effort: a failing close must not mask the pipeline's own outcome.
    Identity-deduplicated: when vision shares the text engine's provider and
    model, ``setup_engines`` reuses the same ``LLMEngine`` instance, so the
    set here collapses both references into a single close.
    """
    vision_engine = getattr(processor.visual_processor, "llm_engine", None)
    engines = {processor.llm_engine, vision_engine} - {None}
    for engine in engines:
        aclose = getattr(engine, "aclose", None)
        if aclose is None:
            continue
        try:
            await aclose()
        except Exception as e:  # teardown must not raise
            logger.debug("Failed to close LLM engine client: %s", e)


async def run_pipeline(
    root_dir: Path,
    provider: str,
    model: str | None = None,
    config: ProcessingConfig | None = None,
    progress_tracker: dict[str, int] | None = None,
) -> list[ProcessingResult]:
    """Core processing pipeline orchestration.

    Headless-friendly: ``config`` may be a plain ``ProcessingConfig`` — the
    pipeline reads no settings singleton at call time; every knob (engine
    construction, benchmark sampling) arrives through ``config``, whose
    settings-derived values are populated exclusively by
    ``ProcessingConfig.from_app_settings``. Callers wanting settings defaults
    build their config through that classmethod.
    """
    if config is None:
        config = ProcessingConfig()

    # 1. Setup. Plain 3-tuple unpack (not attribute access): a substitute
    # setup_engines returning the historical plain tuple must keep working.
    _ocr_engine, _llm_engine, processor = await setup_engines(provider, model, config)
    # A fresh log per call: stale rows from an interrupted earlier run in the
    # same process can never leak, and concurrent runs cannot share a buffer.
    eval_log = EvaluationLog()

    try:
        # Every file moved by this pipeline shares one undo run id, so a later
        # `renai undo` reverts exactly this run (issue #243). Scoped inside the
        # try: a failed setup must not leave the run id attached to this async
        # context, and overlapping in-process runs keep separate ids.
        with undo_run_scope():
            await processor.setup_move_folders(root_dir)

            # 2. Collection (KeyboardInterrupt propagates to the CLI, which owns exit UX).
            # The directory walk is blocking I/O (rglob over potentially large or
            # network trees), so it runs off the event loop like every other
            # filesystem step in the pipeline. The stop event lets a cancelled run
            # break the worker out instead of blocking shutdown until the walk ends.
            stop_event = threading.Event()
            try:
                file_paths = await asyncio.to_thread(
                    collect_files,
                    root_dir,
                    processor,
                    config.recursive,
                    config.rename_images,
                    stop_event,
                )
            except asyncio.CancelledError:
                stop_event.set()
                raise
            if progress_tracker is not None:
                progress_tracker["total"] = len(file_paths)

            console.print()

            # 3. Execution Loop
            results = await _execute_processing_loop(
                processor,
                file_paths,
                provider,
                model,
                config,
                progress_tracker=progress_tracker,
                eval_log=eval_log,
            )

            # 4. Final Summary Card (Static, will stay in terminal history)
            if not config.benchmark and results:
                print_final_summary(results, config.dry_run, console=console)

            return results
    finally:
        # Flushing in `finally` guarantees buffered evaluation entries reach
        # disk even on KeyboardInterrupt or an unexpected mid-loop error.
        await eval_log.flush()
        # Direct helper call, not RunContext.aclose(): a non-RunContext
        # substitute for setup_engines (the historical monkeypatch/library
        # seam) has no aclose() to call, and teardown must not raise an
        # AttributeError that would mask the pipeline's own outcome.
        await _close_llm_engines(processor)


async def log_evaluation_result(
    file_path: Path,
    provider: str,
    model: str,
    metadata: Any,
    error: str | None = None,
) -> None:
    """Deprecated compatibility shim; prefer a run-scoped ``EvaluationLog``.

    Emits a :class:`DeprecationWarning` on every call and is scheduled for
    removal in the next major release. It still writes the row immediately so
    the historical public helper cannot leave buffered state behind between
    runs.
    """
    warnings.warn(
        "log_evaluation_result is deprecated and will be removed in the next major "
        "release; use a run-scoped EvaluationLog instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    log = EvaluationLog()
    await log.log(file_path, provider, model, metadata, error=error)
    await log.flush()


async def run_evaluation_pipeline(
    root_dir: Path,
    provider_filter: str | None = None,
    workers: int = 4,
) -> None:
    """Run evaluation for multiple models asynchronously."""
    target_models = _resolve_target_models(provider_filter)

    if not target_models:
        console.print(orch_msg.Eval.NO_MODELS)
        return

    console.print(orch_msg.Eval.HEADER)
    console.print(orch_msg.Eval.TARGET.format(escape(str(root_dir))))
    console.print(orch_msg.Eval.MODEL_COUNT.format(len(target_models)))

    all_eval_results: dict[str, list[ProcessingResult]] = {}

    for provider, model_name in target_models:
        console.print(orch_msg.Eval.PER_PROVIDER.format(escape(provider), escape(model_name)))

        try:
            results = await run_pipeline(
                root_dir=root_dir,
                provider=provider,
                model=model_name,
                config=ProcessingConfig.from_app_settings(
                    mode="evaluate",
                    workers=workers,
                    recursive=False,
                    fallback_mode=FallbackMode.OCR,
                    # Evaluate must never quarantine or relocate files, regardless
                    # of settings: from_app_settings derives skip_ocr_checks from
                    # skip_needs_ocr, so both quarantine knobs are forced off here
                    # (BookProcessor re-enforces the same invariants, issue #245).
                    move_scan_failures=False,
                    skip_ocr_checks=False,
                ),
            )
        except ConfigurationError as exc:
            console.print(
                Text.assemble(
                    ("Skipping ", "yellow"),
                    (f"{provider}/{model_name}", "bold yellow"),
                    (f": {exc}", "red"),
                )
            )
            all_eval_results[f"{provider}/{model_name}"] = []
            continue
        all_eval_results[f"{provider}/{model_name}"] = results
        console.print(orch_msg.Eval.RESULTS_LOGGED.format(escape(str(EVAL_LOG_FILE))))

    print_evaluation_summary(all_eval_results, console=console)


def _resolve_target_models(provider_filter: str | None) -> list[tuple[str, str]]:
    """Resolve configured models to a list of (provider, model_name) pairs."""
    target_models: list[tuple[str, str]] = []
    if provider_filter:
        models = load_eval_models(provider_filter)
        for m in models:
            target_models.append((provider_filter, m))
    else:
        all_models = load_all_eval_models()
        for prov, models in all_models.items():
            for m in models:
                target_models.append((prov, m))
    return target_models
