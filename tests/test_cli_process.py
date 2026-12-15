import logging
from unittest.mock import AsyncMock, patch

import pytest
import typer
from rich.console import Console
from rich.panel import Panel

from renai.cli import display_warnings, evaluate_cmd, process_cmd
from renai.models.schemas import FallbackMode, ProcessingConfig


def test_process_cmd_nonexistent_directory():
    """Verify process_cmd raises Exit(code=1) when directory does not exist."""
    with patch("renai.cli.console") as mock_console:
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(
                directory="/nonexistent/directory/path/that/does/not/exist",
                mode="rename",
                provider="openai",
                model="gpt-4",
                workers=2,
                ocr_enhanced=False,
                debug_ocr=False,
                use_mutool=False,
                mutool_path="",
                extractor="pymupdf",
                text_length=1000,
                text_extraction="regular",
                extraction_pages=5,
                recursive=False,
                update_metadata=False,
                fallback_mode=FallbackMode.OCR,
                move_scan_failures=False,
                rename_images=False,
                exif=False,
                benchmark=False,
                vision_max_pages=3,
            )
        assert exc_info.value.exit_code == 1
        assert mock_console.print.call_count == 1
        assert "Error: Directory not found" in str(mock_console.print.call_args[0][0])


def test_process_cmd_success(tmp_path):
    """Verify process_cmd resolves directory and successfully invokes run_pipeline."""
    with (
        patch("renai.cli.run_pipeline", new_callable=AsyncMock) as mock_run_pipeline,
        patch("renai.cli.display_warnings") as mock_warnings,
        patch("renai.cli._print_process_header") as mock_header,
        patch("renai.utils.models_dev.is_vision_supported", return_value=True),
        patch("renai.config.get_effective_vision_model", return_value="gpt-4"),
        patch("renai.cli.app_settings.vision_provider", None),
        patch("renai.cli.app_settings.vision_model", None),
    ):
        process_cmd(
            directory=str(tmp_path),
            mode="rename",
            provider="openai",
            model="gpt-4",
            workers=2,
            ocr_enhanced=True,
            debug_ocr=False,
            use_mutool=False,
            mutool_path="",
            extractor="pymupdf",
            text_length=1000,
            text_extraction="regular",
            extraction_pages=5,
            recursive=True,
            update_metadata=True,
            fallback_mode=FallbackMode.OCR,
            move_scan_failures=False,
            rename_images=True,
            exif=True,
            benchmark=False,
            vision_max_pages=4,
        )

        assert mock_header.call_count == 1
        # display_warnings takes the built ProcessingConfig (the SSoT) so its
        # warning names the model that will actually run vision.
        mock_warnings.assert_called_once()
        warn_args = mock_warnings.call_args[0]
        assert warn_args[0] == "rename"
        assert warn_args[1] is True
        warn_config = warn_args[2]
        assert warn_config.fallback_mode == FallbackMode.OCR
        assert warn_config.rename_images is True
        assert warn_config.is_vision_required is True
        assert mock_run_pipeline.call_count == 1

        # Verify passed arguments
        kwargs = mock_run_pipeline.call_args[1]
        assert kwargs["root_dir"] == tmp_path.resolve()
        assert kwargs["provider"] == "openai"
        assert kwargs["model"] == "gpt-4"

        config = kwargs["config"]
        assert config.mode == "rename"
        assert config.workers == 2
        assert config.ocr_enhanced is True
        assert config.recursive is True
        assert config.update_metadata is True
        assert config.fallback_mode == FallbackMode.OCR
        assert config.rename_images is True
        assert config.add_exif_date is True
        assert config.vision_max_pages == 4


def test_display_warnings_unverified_vision_names_effective_model():
    """The unverified-vision row must name the model that will actually run,
    including --vision-model / --vision-provider overrides (carried on the config),
    and the rendered warning panel must actually include that row."""
    config = ProcessingConfig(
        fallback_mode=FallbackMode.VISION,
        vision_provider="custom",
        vision_model="custom-vision-model",
    )
    with (
        patch("renai.cli.app_settings.show_warnings", True),
        patch("renai.utils.models_dev.is_catalog_available", return_value=False),
        patch(
            "renai.messages.cli.Warn.desc_vision_unverified", return_value="UNVERIFIED"
        ) as mock_desc,
        patch("renai.cli.console.print") as mock_print,
        patch("sys.stdin.isatty", return_value=False),
    ):
        display_warnings("rename", False, config)

    mock_desc.assert_called_once_with("custom-vision-model")
    mock_print.assert_called_once()
    panel = mock_print.call_args.args[0]
    assert isinstance(panel, Panel)
    render_console = Console(record=True, width=100, force_terminal=False)
    with render_console.capture() as capture:
        render_console.print(panel)
    rendered = capture.get()
    assert "VISION MODEL" in rendered
    assert "UNVERIFIED" in rendered


def test_display_warnings_treats_catalog_check_failure_as_unavailable():
    """A crashy catalog check degrades to the unverified warning instead of crashing."""
    config = ProcessingConfig(
        fallback_mode=FallbackMode.VISION,
        vision_provider="custom",
        vision_model="custom-vision-model",
    )
    with (
        patch("renai.cli.app_settings.show_warnings", True),
        patch("renai.utils.models_dev.is_catalog_available", side_effect=RuntimeError("boom")),
        patch(
            "renai.messages.cli.Warn.desc_vision_unverified", return_value="UNVERIFIED"
        ) as mock_desc,
        patch("renai.cli.console.print") as mock_print,
        patch("sys.stdin.isatty", return_value=False),
    ):
        display_warnings("rename", False, config)

    mock_desc.assert_called_once_with("custom-vision-model")
    mock_print.assert_called_once()


def test_display_warnings_silent_for_unlisted_model_in_loaded_catalog():
    """A loaded catalog that merely lacks the model stays silent: 'unknown' is
    a deliberate outcome for custom/self-hosted models, not a lookup failure."""
    config = ProcessingConfig(
        fallback_mode=FallbackMode.VISION,
        vision_provider="custom",
        vision_model="self-hosted-model",
    )
    with (
        patch("renai.cli.app_settings.show_warnings", True),
        patch("renai.utils.models_dev.is_catalog_available", return_value=True),
        patch("renai.messages.cli.Warn.desc_vision_unverified") as mock_desc,
        patch("renai.cli.console.print"),
        patch("sys.stdin.isatty", return_value=False),
    ):
        display_warnings("rename", False, config)

    mock_desc.assert_not_called()


def test_evaluate_cmd_keyboard_interrupt_exits_130(tmp_path):
    """A cancelled evaluation must fail like a cancelled process run
    (issue #257 convention: cancelled is non-zero), not exit 0."""
    with (
        patch("renai.cli.run_evaluation_pipeline", side_effect=KeyboardInterrupt),
        patch("renai.cli.console") as mock_console,
    ):
        with pytest.raises(typer.Exit) as exc_info:
            evaluate_cmd(directory=str(tmp_path))

    assert exc_info.value.exit_code == 130
    mock_console.print.assert_any_call("\n[yellow]Evaluation cancelled.[/yellow]")


def test_process_cmd_keyboard_interrupt(tmp_path):
    """Verify process_cmd handles KeyboardInterrupt gracefully."""
    with (
        patch("renai.cli.run_pipeline", side_effect=KeyboardInterrupt),
        patch("renai.cli.display_warnings"),
        patch("renai.cli._print_process_header"),
        patch("renai.cli.console") as mock_console,
    ):
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(
                directory=str(tmp_path),
                mode="rename",
                provider="openai",
                model="gpt-4",
                workers=2,
                ocr_enhanced=False,
                debug_ocr=False,
                use_mutool=False,
                mutool_path="",
                extractor="pymupdf",
                text_length=1000,
                text_extraction="regular",
                extraction_pages=5,
                recursive=False,
                update_metadata=False,
                fallback_mode=FallbackMode.OCR,
                move_scan_failures=False,
                rename_images=False,
                exif=False,
                benchmark=False,
                vision_max_pages=3,
            )
        assert exc_info.value.exit_code == 130
        mock_console.print.assert_any_call("\n[yellow]Cancelled by user. Exiting...[/yellow]")


def test_process_cmd_configuration_error(tmp_path):
    """Verify ConfigurationError from the pipeline renders the setup-failed message and exits 1."""
    from renai.exceptions import ConfigurationError
    from renai.messages import cli as msg

    with (
        patch(
            "renai.cli.run_pipeline",
            side_effect=ConfigurationError("Unknown provider: 'bogus'."),
        ),
        patch("renai.cli.display_warnings"),
        patch("renai.cli._print_process_header"),
        patch("renai.cli.console") as mock_console,
    ):
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(
                directory=str(tmp_path),
                mode="rename",
                provider="bogus",
                model="gpt-4",
                workers=2,
                ocr_enhanced=False,
                debug_ocr=False,
                use_mutool=False,
                mutool_path="",
                extractor="pymupdf",
                text_length=1000,
                text_extraction="regular",
                extraction_pages=5,
                recursive=False,
                update_metadata=False,
                fallback_mode=FallbackMode.OCR,
                move_scan_failures=False,
                rename_images=False,
                exif=False,
                benchmark=False,
                vision_max_pages=3,
            )
        assert exc_info.value.exit_code == 1
        mock_console.print.assert_any_call(
            msg.Error.SETUP_FAILED.format("Unknown provider: 'bogus'.")
        )


def test_process_cmd_rejects_none_fallback_mode(tmp_path):
    """Verify the CLI rejects the internal-only NONE sentinel as an explicit flag."""
    from renai.messages import cli as msg

    with patch("renai.cli.console") as mock_console:
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(
                directory=str(tmp_path),
                mode="rename",
                provider="openai",
                model="gpt-4",
                workers=2,
                ocr_enhanced=False,
                debug_ocr=False,
                use_mutool=False,
                mutool_path="",
                extractor="pymupdf",
                text_length=1000,
                text_extraction="regular",
                extraction_pages=5,
                recursive=False,
                update_metadata=False,
                fallback_mode=FallbackMode.NONE,
                move_scan_failures=False,
                rename_images=False,
                exif=False,
                benchmark=False,
                vision_max_pages=3,
            )
        assert exc_info.value.exit_code == 1
        assert msg.Error.FALLBACK_NONE_REJECTED in str(mock_console.print.call_args[0][0])


def test_process_cmd_settings_none_fallback_is_accepted(tmp_path):
    """RENAI_FALLBACK_MODE=none (settings) stays an accepted sentinel: it flows through
    as FallbackMode.NONE and BookProcessor remaps it to OCR -- no CLI rejection, no crash."""
    with (
        patch("renai.cli.run_pipeline", new_callable=AsyncMock) as mock_run_pipeline,
        patch("renai.cli.display_warnings"),
        patch("renai.cli._print_process_header"),
        patch("renai.cli.app_settings") as mock_settings,
        patch("renai.cli.console"),
    ):
        mock_settings.fallback_mode = "none"
        mock_settings.skip_needs_ocr = False
        mock_settings.head_ratio = 0.7
        mock_settings.min_sufficient_text = 200
        mock_settings.vision_image_max_size = 1024
        mock_settings.vision_image_quality = 85
        mock_settings.vision_dpi = 150

        process_cmd(
            directory=str(tmp_path),
            mode="rename",
            provider="openai",
            model="gpt-4",
            workers=2,
            ocr_enhanced=False,
            debug_ocr=False,
            use_mutool=False,
            mutool_path="",
            extractor="pymupdf",
            text_length=1000,
            text_extraction="regular",
            extraction_pages=5,
            recursive=False,
            update_metadata=False,
            fallback_mode=None,
            move_scan_failures=False,
            rename_images=False,
            exif=False,
            benchmark=False,
            vision_max_pages=3,
        )

        config = mock_run_pipeline.call_args[1]["config"]
        assert config.fallback_mode == FallbackMode.NONE


def _config_for_guard(**overrides):
    """Build a minimal ProcessingConfig for the guard as a pure function."""
    return ProcessingConfig(**overrides)


def test_check_vision_model_guard_missing_model_aborts():
    from renai.cli import check_vision_model_guard

    with (
        patch("renai.config.get_effective_vision_model", return_value=None),
        patch("renai.cli.console.print") as mock_print,
    ):
        with pytest.raises(typer.Exit) as exc_info:
            check_vision_model_guard(
                _config_for_guard(fallback_mode=FallbackMode.VISION),
            )
        assert exc_info.value.exit_code == 1
        assert mock_print.call_count == 1


def test_check_vision_model_guard_non_vision_model_aborts():
    from renai.cli import check_vision_model_guard

    with (
        patch("renai.config.providers.get_effective_vision_model", return_value="llama3-text"),
        patch("renai.utils.models_dev.is_vision_supported", return_value=False),
        patch("renai.cli.console.print") as mock_print,
    ):
        with pytest.raises(typer.Exit) as exc_info:
            check_vision_model_guard(
                _config_for_guard(
                    fallback_mode=FallbackMode.OCR, rename_images=True, vision_model="llama3-text"
                ),
            )
        assert exc_info.value.exit_code == 1
        assert mock_print.call_count == 1


def test_check_vision_model_guard_passes_when_no_vision_needed():
    """Non-vision configs skip the guard entirely — even with no vision model set."""
    from renai.cli import check_vision_model_guard

    with (
        patch("renai.config.get_effective_vision_model") as mock_effective,
        patch("renai.cli.console.print") as mock_print,
    ):
        check_vision_model_guard(
            _config_for_guard(fallback_mode=FallbackMode.OCR, rename_images=False)
        )
    mock_effective.assert_not_called()
    mock_print.assert_not_called()


def test_check_vision_model_guard_passes_with_supported_config_model():
    """A supported vision model on the config lets the run proceed."""
    from renai.cli import check_vision_model_guard

    with (
        patch("renai.utils.models_dev.is_vision_supported", return_value=True) as mock_support,
        patch("renai.cli.console.print") as mock_print,
    ):
        check_vision_model_guard(
            _config_for_guard(fallback_mode=FallbackMode.VISION, vision_model="gpt-4o")
        )
    mock_support.assert_called_once_with("gpt-4o")
    mock_print.assert_not_called()


def test_vision_support_lookup_failure_degrades_and_warns_once(caplog):
    """A catalog lookup failure degrades to None and warns once per process.

    The "once per run" state lives at module scope, so the test resets it
    around itself to stay order-independent.
    """
    from renai import cli

    cli._vision_lookup_state["warned"] = False
    try:
        with patch(
            "renai.utils.models_dev.is_vision_supported", side_effect=RuntimeError("offline")
        ):
            with caplog.at_level(logging.WARNING):
                assert cli._vision_support_for("m-1") is None
            assert "Vision capability catalog lookup failed" in caplog.text

            caplog.clear()
            with caplog.at_level(logging.WARNING):
                assert cli._vision_support_for("m-2") is None
            assert "Vision capability catalog lookup failed" not in caplog.text
    finally:
        cli._vision_lookup_state["warned"] = False


def test_process_cmd_invalid_settings_reports_and_exits():
    """A settings load failure must exit 1 with a clear message, not run on defaults."""
    from pydantic import ValidationError

    error_details = {
        "type": "greater_than_equal",
        "loc": ("workers",),
        "input": 0,
        "ctx": {"ge": 1},
    }
    validation_error = ValidationError.from_exception_data("AppSettings", [error_details])

    with (
        patch("renai.cli.console") as mock_console,
        patch("renai.cli.config_load_error", validation_error),
    ):
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(directory=".", mode="rename")
        assert exc_info.value.exit_code == 1
        printed = str(mock_console.print.call_args_list[0][0][0])
        assert "workers" in printed
        assert "settings file is invalid" in printed


def test_process_cmd_invalid_fallback_mode_exits_cleanly():
    """An invalid fallback_mode must map to a clear exit, not a raw ValueError."""
    with (
        patch("renai.cli.console") as mock_console,
        patch("renai.cli.config_load_error", None),
        patch("renai.cli.app_settings.fallback_mode", "bogus"),
    ):
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(directory=".", mode="rename")
        assert exc_info.value.exit_code == 1
        printed = str(mock_console.print.call_args_list[0][0][0])
        assert "fallback_mode" in printed
        assert "none, ocr, vision, move" in printed


def test_process_cmd_config_error_precedes_vision_guard(tmp_path):
    """Error-precedence pin (#SSoT guard): the config is built BEFORE the vision
    guard, so an invalid settings fallback_mode (masked by a valid CLI flag)
    surfaces as a friendly panel instead of the vision-guard abort or a raw
    ValueError traceback — even when the vision model would be aborted on."""
    with (
        patch("renai.cli.console") as mock_console,
        patch("renai.cli.app_settings.fallback_mode", "bogus"),
        patch("renai.utils.models_dev.is_vision_supported", return_value=False),
        patch("renai.config.providers.get_effective_vision_model", return_value="llama3-text"),
    ):
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(
                directory=str(tmp_path),
                mode="rename",
                fallback_mode=FallbackMode.VISION,
                vision_model="llama3-text",
            )
        assert exc_info.value.exit_code == 1
        printed = str(mock_console.print.call_args_list[0][0][0])
        # The config-validation message wins over the vision-guard abort text.
        assert "fallback_mode" in printed
        assert "none, ocr, vision, move" in printed


def test_process_cmd_unrelated_config_valueerror_not_mislabeled(tmp_path):
    """A ValueError from config construction that is NOT about fallback_mode
    must render its own message, not the fallback-mode remediation text."""
    with (
        patch("renai.cli.console") as mock_console,
        patch(
            "renai.models.schemas.ProcessingConfig.from_app_settings",
            side_effect=ValueError("boom: bad crop setting"),
        ),
    ):
        with pytest.raises(typer.Exit) as exc_info:
            process_cmd(
                directory=str(tmp_path),
                mode="rename",
                fallback_mode=FallbackMode.OCR,
            )
        assert exc_info.value.exit_code == 1
        printed = str(mock_console.print.call_args_list[0][0][0])
        assert "boom: bad crop setting" in printed
        assert "none, ocr, vision, move" not in printed
