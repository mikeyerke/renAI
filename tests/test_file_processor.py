import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from renai.file_ops.operations import safe_move_file
from renai.models.schemas import BookMetadata, FallbackMode, ProcessingConfig
from renai.processors.book import BookProcessor


class TestSafeMoveFile:
    """Test safe_move_file function."""

    def test_move_file_success(self, tmp_path):
        """Test successful file move."""
        source = tmp_path / "source.txt"
        dest = tmp_path / "dest.txt"
        source.write_text("content")

        result = safe_move_file(source, dest)
        assert result == dest
        assert not source.exists()
        assert dest.exists()
        assert dest.read_text() == "content"


class TestBookProcessor:
    """Test BookProcessor class asynchronously."""

    @pytest.fixture
    def mock_ocr(self):
        return MagicMock()

    @pytest.fixture
    def mock_llm(self):
        llm = MagicMock()
        llm.model_name = "test-model"
        return llm

    @pytest.fixture
    def processor(self, mock_ocr, mock_llm):
        return BookProcessor(mock_ocr, ProcessingConfig(), mock_llm)

    def make_processor(self, mock_ocr, mock_llm, **config_kwargs):
        return BookProcessor(mock_ocr, ProcessingConfig(**config_kwargs), mock_llm)

    def test_init_missing_ocr_engine_raises(self):
        """Verify that initializing BookProcessor without OCR engine raises ConfigurationError."""
        from renai.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="OCR engine is required"):
            BookProcessor(None, ProcessingConfig())

    def test_init_missing_config_raises(self, mock_ocr):
        """Verify that initializing BookProcessor without config raises ConfigurationError."""
        from renai.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="processing configuration is required"):
            BookProcessor(mock_ocr, None)

    @pytest.mark.asyncio
    async def test_benchmark_extract_bypasses_cache_without_fallback(self, processor):
        """Benchmark passes must do real extraction: no cache, no fallback side effects."""
        processor.text_extractor.extract = AsyncMock(return_value="x" * 500)

        assert await processor.benchmark_extract(Path("book.pdf")) is True
        processor.text_extractor.extract.assert_awaited_once_with(
            Path("book.pdf"),
            fallback=FallbackMode.NONE,
            use_cache=False,
        )

    @pytest.mark.asyncio
    async def test_benchmark_extract_insufficient_text_is_failure(self, processor):
        """Text at or below min_sufficient_text is not a successful extraction."""
        threshold = processor.text_extractor.min_sufficient_text
        processor.text_extractor.extract = AsyncMock(return_value="x" * threshold)

        assert await processor.benchmark_extract(Path("scan.pdf")) is False

    @pytest.mark.asyncio
    async def test_benchmark_extract_error_does_not_abort_run(self, processor, caplog):
        """One unreadable file must count as a failure, not crash the benchmark."""
        processor.text_extractor.extract = AsyncMock(side_effect=OSError("corrupt pdf"))

        assert await processor.benchmark_extract(Path("broken.pdf")) is False
        assert "Benchmark extraction failed for broken.pdf" in caplog.text

    @pytest.mark.asyncio
    async def test_process_file_with_cache(self, processor, tmp_path):
        """Test that process_file uses cache asynchronously."""
        test_file = tmp_path / "book.pdf"
        test_file.write_text("content")

        file_hash = "test_hash"
        cached_metadata = BookMetadata(
            title="Cached Title",
            author="Cached Author",
            category="Fiction",
            language="en",
        )

        with (
            patch("renai.processors.book.get_file_hash", return_value=file_hash),
            patch(
                "renai.cache.middleware.read_metadata_cache",
                return_value=(cached_metadata, None),
            ),
            patch("renai.file_ops.organizer.safe_move_file", side_effect=lambda s, d, **kwargs: d),
        ):
            result = await processor.process_file(test_file)

        assert result.success is True
        assert result.metadata["title"] == "Cached Title"
        # Verify LLM was NOT called due to cache hit
        processor.llm_engine.get_book_metadata.assert_not_called()

    @pytest.mark.asyncio
    async def test_process_file_copy_mode_preserves_source(self, mock_ocr, mock_llm, tmp_path):
        """Test that copy mode routes to the organizer and never deletes the source."""
        processor = self.make_processor(mock_ocr, mock_llm, mode="copy")
        test_file = tmp_path / "book.pdf"
        test_file.write_text("content")

        file_hash = "test_hash"
        cached_metadata = BookMetadata(
            title="Copied Title",
            author="Cached Author",
            category="Fiction",
            language="en",
        )

        with (
            patch("renai.processors.book.get_file_hash", return_value=file_hash),
            patch(
                "renai.cache.middleware.read_metadata_cache",
                return_value=(cached_metadata, None),
            ),
            patch(
                "renai.file_ops.organizer.safe_copy_file",
                side_effect=lambda s, d, **kwargs: d,
            ) as mock_copy,
            patch(
                "renai.file_ops.organizer.safe_move_file",
                side_effect=AssertionError("copy mode must not move files"),
            ),
        ):
            result = await processor.process_file(test_file)

        assert result.success is True
        mock_copy.assert_called_once()
        # The renamed copy is reported as the new path and the original is intact
        assert result.file_path is not None
        assert result.file_path != test_file
        assert "Copied Title" in result.file_path.name
        assert test_file.exists()

    @pytest.mark.asyncio
    async def test_process_file_passes_move_fallback_to_extractor(self, mock_ocr, mock_llm):
        """Test that --fallback-mode move reaches the text extractor as MOVE_TO_FOLDER."""
        processor = self.make_processor(
            mock_ocr, mock_llm, fallback_mode=FallbackMode.MOVE_TO_FOLDER
        )
        test_file = Path("whatever.pdf")

        with (
            patch("renai.processors.book.get_file_hash", return_value="hash"),
            patch.object(processor.text_extractor, "extract", AsyncMock(return_value="")) as ex,
        ):
            await processor.process_file(test_file)

        assert ex.await_args.kwargs["fallback"] == FallbackMode.MOVE_TO_FOLDER

    @pytest.mark.asyncio
    async def test_process_file_passes_vision_fallback_to_extractor(self, mock_ocr, mock_llm):
        """Test that --fallback-mode vision reaches the extractor as VISION (no OCR, no
        skip_needs_ocr quarantine that would move the file before vision runs)."""
        processor = self.make_processor(mock_ocr, mock_llm, fallback_mode=FallbackMode.VISION)
        test_file = Path("whatever.pdf")

        with (
            patch("renai.processors.book.get_file_hash", return_value="hash"),
            patch.object(processor.text_extractor, "extract", AsyncMock(return_value="")) as ex,
        ):
            await processor.process_file(test_file)

        assert ex.await_args.kwargs["fallback"] == FallbackMode.VISION

    @pytest.mark.asyncio
    async def test_process_file_default_fallback_is_ocr(self, mock_ocr, mock_llm):
        """Test that none/ocr fallback modes keep the extractor's OCR fallback."""
        for fallback in (FallbackMode.NONE, FallbackMode.OCR):
            processor = self.make_processor(mock_ocr, mock_llm, fallback_mode=fallback)
            test_file = Path("whatever.pdf")

            with (
                patch("renai.processors.book.get_file_hash", return_value="hash"),
                patch.object(processor.text_extractor, "extract", AsyncMock(return_value="")) as ex,
            ):
                await processor.process_file(test_file)

            assert ex.await_args.kwargs["fallback"] == FallbackMode.OCR

    @pytest.mark.asyncio
    async def test_process_file_extraction_failure(self, processor, tmp_path):
        """Test handling of extraction failure."""
        test_file = tmp_path / "empty.pdf"
        test_file.write_text("")

        with patch("renai.processors.book.get_file_hash", return_value="hash"):
            with patch.object(processor.text_extractor, "extract", AsyncMock(return_value="")):
                result = await processor.process_file(test_file)

        assert result.success is False
        assert "Extraction failed" in result.error

    @pytest.mark.asyncio
    async def test_process_file_symlink(self, processor, tmp_path):
        """Test process_file skips symlink."""
        link = tmp_path / "symlink.pdf"
        target = tmp_path / "target.pdf"
        target.write_text("target content")
        link.symlink_to(target)

        result = await processor.process_file(link)
        assert result.success is False
        assert result.error == "Symlink skipped"

    @pytest.mark.asyncio
    async def test_process_file_evaluate_mode(self, mock_ocr, mock_llm, tmp_path):
        """Test process_file in evaluate mode."""
        processor = self.make_processor(mock_ocr, mock_llm, mode="evaluate")
        test_file = tmp_path / "book.pdf"
        test_file.write_text("content")

        file_hash = "test_hash"
        metadata = BookMetadata(
            title="Book Title",
            author="Author",
            category="Fiction",
            language="en",
        )

        with (
            patch("renai.processors.book.get_file_hash", return_value=file_hash),
            patch.object(processor, "_resolve_metadata", return_value=(metadata, False)),
        ):
            result = await processor.process_file(test_file)

        assert result.success is True
        assert result.metadata["title"] == "Book Title"

    @pytest.mark.asyncio
    async def test_process_file_exception_handling(self, processor, tmp_path):
        """Test process_file handles exceptions gracefully."""
        test_file = tmp_path / "error.pdf"
        test_file.write_text("content")

        with patch("renai.processors.book.get_file_hash", side_effect=Exception("Hashing failed")):
            result = await processor.process_file(test_file)

        assert result.success is False
        assert "Hashing failed" in result.error

    async def test_process_file_failure_logs_concise_error(self, processor, tmp_path, caplog):
        """Per-file failures log a one-line reason; no traceback at INFO+.

        Log records emitted during processing are buffered and replayed after
        the Rich Live display closes, so an ERROR traceback here would flood
        the terminal between the display and the summary table.
        """
        test_file = tmp_path / "boom.pdf"
        test_file.write_text("content")

        with (
            patch("renai.processors.book.get_file_hash", side_effect=Exception("Hashing failed")),
            caplog.at_level(logging.ERROR, logger="renai.processors.book"),
        ):
            result = await processor.process_file(test_file)

        assert result.success is False
        assert "Hashing failed" in result.error
        error_text = "\n".join(record.getMessage() for record in caplog.records)
        assert "Failed to process boom.pdf" in error_text
        assert "Traceback" not in error_text

    async def test_process_file_failure_traceback_only_at_debug(self, processor, tmp_path, caplog):
        """Opting into DEBUG verbosity restores the full failure traceback."""
        test_file = tmp_path / "boom.pdf"
        test_file.write_text("content")

        with (
            patch("renai.processors.book.get_file_hash", side_effect=Exception("Hashing failed")),
            caplog.at_level(logging.DEBUG, logger="renai.processors.book"),
        ):
            await processor.process_file(test_file)

        assert "Traceback (most recent call last)" in caplog.text
        assert "Hashing failed" in caplog.text

    @pytest.mark.asyncio
    async def test_extract_document_metadata_vision_fallback(self, processor, tmp_path):
        """Test that extract_document_metadata falls back to vision extraction when text is empty."""
        test_file = tmp_path / "empty.pdf"
        test_file.write_text("")

        from renai.processors.text_extractor import FallbackMode

        mock_metadata = BookMetadata(title="Vision Book", category="Article", language="en")
        processor.visual_processor = MagicMock()
        processor.visual_processor.extract_metadata_from_pdf = AsyncMock(return_value=mock_metadata)

        with patch.object(processor.text_extractor, "extract", AsyncMock(return_value="")):
            metadata, is_vision = await processor._extract_document_metadata(
                test_file, fallback_mode=FallbackMode.VISION, file_hash="dummyhash"
            )
            processor.text_extractor.extract.assert_awaited_once_with(
                test_file, file_hash="dummyhash", fallback=FallbackMode.VISION, dry_run=False
            )

        assert metadata == mock_metadata
        assert is_vision is True
        processor.visual_processor.extract_metadata_from_pdf.assert_awaited_once_with(
            test_file, allowed_categories=None
        )

    @pytest.mark.asyncio
    async def test_handle_renaming_vision_doc(self, processor, tmp_path):
        """Test renaming logic for a vision document."""
        test_file = tmp_path / "book.pdf"
        test_file.write_text("content")

        metadata = BookMetadata(
            title="Vision Title",
            author="Vision Author",
            category="Non-Fiction",
            language="tr",
        )

        with (
            patch(
                "renai.file_ops.organizer.build_vision_filename",
                return_value="Vision Title -- Vision Author -- (2026) -- (tr).pdf",
            ) as mock_build_vision,
            patch(
                "renai.file_ops.organizer.safe_move_file",
                return_value=tmp_path / "Vision Title -- Vision Author -- (2026) -- (tr).pdf",
            ),
        ):
            result = await processor.file_organizer.organize_file(
                test_file,
                metadata,
                mode="rename",
                is_vision_doc=True,
            )

        assert result.success is True
        assert result.name == "Vision Title -- Vision Author -- (2026) -- (tr).pdf"

        # Verify it specifically called build_vision_filename with the correct metadata object
        mock_build_vision.assert_called_once_with(metadata, ".pdf", 200, template=None)

    def test_model_resolution_from_engine(self, mock_ocr, mock_llm):
        """processor.model is read live from the engine, not snapshotted from config."""
        mock_llm.provider = "deepinfra"
        mock_llm.model_name = "resolved-model"

        processor = BookProcessor(mock_ocr, ProcessingConfig(), mock_llm)

        assert processor.model == "resolved-model"
        assert processor.provider == "deepinfra"

        # No snapshot: the engine owns identity, so a later engine change wins.
        mock_llm.model_name = "renamed-after-construction"
        mock_llm.provider = "openrouter"
        assert processor.model == "renamed-after-construction"
        assert processor.provider == "openrouter"

    def test_identity_without_engines_is_empty(self, mock_ocr):
        """No LLM engine attached: identity properties return empty strings."""
        processor = BookProcessor(mock_ocr, ProcessingConfig(), llm_engine=None)

        assert processor.provider == ""
        assert processor.model == ""
        assert processor.vision_provider == ""
        assert processor.vision_model == ""

    def test_vision_model_fallback_to_text_engine(self, mock_ocr, mock_llm):
        """Test that vision_provider/vision_model fall back to text engine when no vision engine."""
        mock_llm.provider = "deepinfra"
        mock_llm.model_name = "text-model"

        processor = BookProcessor(mock_ocr, ProcessingConfig(), mock_llm, vision_llm_engine=None)

        assert processor.vision_provider == "deepinfra"
        assert processor.vision_model == "text-model"

    def test_swap_rebuilds_extractor_with_same_config(self, mock_ocr, mock_llm):
        """swap_extractor must rebuild TextExtractor exactly like __init__ does."""
        config = ProcessingConfig(
            extractor="pymupdf",
            text_length=6000,
            text_extraction="head-tail",
            extraction_pages=7,
            head_ratio=0.8,
            min_sufficient_text=900,
        )
        processor = BookProcessor(mock_ocr, config, mock_llm)
        original = processor.text_extractor

        processor.swap_extractor("pdfplumber")

        assert processor.extractor_name == "pdfplumber"
        assert processor.text_extractor is not original
        rebuilt = processor.text_extractor
        assert rebuilt.ocr_engine is mock_ocr
        assert rebuilt.extractor_name == "pdfplumber"
        assert rebuilt.target_length == 6000
        assert rebuilt.text_extraction_mode == "head-tail"
        assert rebuilt.extraction_pages == 7
        assert rebuilt.head_ratio == 0.8
        assert rebuilt.min_sufficient_text == 900

    def test_swap_twice_keeps_tracking_latest(self, mock_ocr, mock_llm):
        processor = BookProcessor(mock_ocr, ProcessingConfig(), mock_llm)

        processor.swap_extractor("pdfplumber")
        first = processor.text_extractor
        processor.swap_extractor("pypdf")

        assert processor.extractor_name == "pypdf"
        assert processor.text_extractor is not first
        assert processor.text_extractor.extractor_name == "pypdf"

    def test_swap_preserves_quarantine_run_state(self, mock_ocr, mock_llm, tmp_path):
        """swap_extractor must carry setup_move_folders run-state across the rebuild.

        Regression: benchmark mode calls setup_move_folders once, then swaps the
        extractor several times — the rebuild used to reset quarantine policy,
        so extractors after the first silently stopped quarantining scan
        failures and moved files inconsistently mid-benchmark.
        """
        processor = BookProcessor(mock_ocr, ProcessingConfig(), mock_llm)

        original_lock = processor.text_extractor._move_lock
        processor.text_extractor.setup_move_folders(
            tmp_path,
            skip_ocr_checks=True,
            move_scan_failures=True,
        )

        processor.swap_extractor("pdfplumber")

        rebuilt = processor.text_extractor
        assert rebuilt.quarantine.needs_scan_dir == tmp_path / "Needs_Scan"
        assert rebuilt.skip_scan_files is True
        assert rebuilt.quarantine.scan_failures_dir == tmp_path / "Scan_Failures"
        assert rebuilt.move_scan_failures is True
        assert rebuilt.fallback_base_dir == tmp_path
        assert rebuilt._move_lock is original_lock

    def test_swap_keeps_default_run_state(self, mock_ocr, mock_llm):
        """Swapping without setup_move_folders must leave quarantine disabled."""
        processor = BookProcessor(mock_ocr, ProcessingConfig(), mock_llm)

        processor.swap_extractor("pdfplumber")

        rebuilt = processor.text_extractor
        assert rebuilt.quarantine.needs_scan_dir is None
        assert rebuilt.skip_scan_files is False
        assert rebuilt.quarantine.scan_failures_dir is None
        assert rebuilt.move_scan_failures is False
        assert rebuilt.fallback_base_dir is None

    def test_quarantine_contains_reads_live_state_across_swap(self, mock_ocr, mock_llm, tmp_path):
        """The pipeline query answers from the current extractor's quarantine state.

        collect_files stopped reaching through ``text_extractor.quarantine``;
        this pins that the narrow query still tracks the state swap_extractor
        carries across rebuilds.
        """
        processor = BookProcessor(mock_ocr, ProcessingConfig(), mock_llm)
        processor.text_extractor.setup_move_folders(
            tmp_path,
            skip_ocr_checks=True,
            move_scan_failures=True,
        )
        processor.swap_extractor("pdfplumber")

        assert processor.quarantine_contains(tmp_path / "Needs_Scan" / "inside.pdf") is True
        assert processor.quarantine_contains(tmp_path / "outside.pdf") is False

    def test_vision_available_mirrors_engine_truthiness(self, mock_ocr, mock_llm):
        """No dedicated vision engine: availability falls back to the text engine.

        BookProcessor resolves ``vision_llm_engine = vision_llm_engine or
        llm_engine`` at construction, so the gate reads "an LLM engine
        exists" — exactly what this property preserves.
        """
        processor = BookProcessor(mock_ocr, ProcessingConfig())
        assert processor.vision_available is False

        processor = BookProcessor(mock_ocr, ProcessingConfig(), mock_llm)
        assert processor.vision_available is True


# Simplified version for the plan
