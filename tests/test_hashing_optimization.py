from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from renai.cache.manager import TextCacheKey, text_settings_fingerprint
from renai.config import get_max_text_read_size
from renai.engines.ocr import OCREngine
from renai.processors.text_extractor import TextExtractor


class TestHashingOptimization:
    @pytest.mark.asyncio
    async def test_extract_uses_provided_hash(self):
        """Verify that get_file_hash is NOT called when file_hash is provided."""
        ocr_engine = MagicMock()
        ocr_engine.enhanced = False
        ocr_engine.use_mutool = False
        extractor = TextExtractor(ocr_engine=ocr_engine)
        file_path = Path("test.txt")
        provided_hash = "precomputed_hash"

        # Mocking for asyncio.to_thread and other async flows is tricky if we don't mock correctly
        with (
            patch("renai.processors.text_extractor.get_file_hash") as mock_get_hash,
            patch("renai.processors.text_extractor.read_text_cache") as mock_read_cache,
            patch("renai.processors.text_extractor.write_text_cache"),
        ):
            mock_read_cache.return_value = "cached text"

            result = await extractor.extract(file_path, file_hash=provided_hash)

            assert result == "cached text"
            mock_get_hash.assert_not_called()
            mock_read_cache.assert_called_once()
            key = mock_read_cache.call_args[0][0]
            assert isinstance(key, TextCacheKey)
            assert key.file_hash == provided_hash
            assert key.fallback == "ocr"  # extract() default fallback

    @pytest.mark.asyncio
    async def test_extract_computes_hash_if_not_provided(self):
        """Verify that get_file_hash IS called when file_hash is NOT provided."""
        ocr_engine = MagicMock()
        ocr_engine.enhanced = False
        ocr_engine.use_mutool = False
        extractor = TextExtractor(ocr_engine=ocr_engine)
        file_path = Path("test.txt")
        computed_hash = "computed_hash"

        with (
            patch("renai.processors.text_extractor.get_file_hash") as mock_get_hash,
            patch("renai.processors.text_extractor.read_text_cache") as mock_read_cache,
            patch("renai.processors.text_extractor.write_text_cache"),
        ):
            mock_get_hash.return_value = computed_hash
            mock_read_cache.return_value = "cached text"

            result = await extractor.extract(file_path, file_hash=None)

            assert result == "cached text"
            mock_get_hash.assert_called_once_with(file_path)
            mock_read_cache.assert_called_once()
            key = mock_read_cache.call_args[0][0]
            assert isinstance(key, TextCacheKey)
            assert key.file_hash == computed_hash


class TestOCRKnobsReachTextCacheFingerprint:
    """End-to-end guard against same-typed field swaps in ``text_extractor.py``.

    The engine-side seam is covered in isolation elsewhere; this test drives a
    real ``OCREngine`` through ``TextExtractor.extract()`` and inspects the key
    actually handed to the cache read.
    """

    async def _fingerprint_for(
        self,
        tmp_path: Path,
        engine: OCREngine,
        min_sufficient_text: int = 100,
        max_text_read_size: int | None = None,
    ) -> str:
        extractor = TextExtractor(ocr_engine=engine, min_sufficient_text=min_sufficient_text)
        with (
            patch(
                "renai.processors.text_extractor.read_text_cache",
                return_value="cached text",
            ) as read_cache,
            patch("renai.processors.text_extractor.write_text_cache"),
        ):
            text = await extractor.extract(tmp_path / "book.pdf", file_hash="fixed-hash")

        assert text == "cached text"
        key = read_cache.call_args[0][0]
        assert isinstance(key, TextCacheKey)
        assert key.file_hash == "fixed-hash"

        # Recompute the fingerprint with the intended field mapping. Merely
        # comparing two different engines cannot detect a swap of two
        # same-typed knobs (e.g. ``ocr_psm`` and ``ocr_head_pages``), because
        # a permutation still changes the digest between the two runs.
        ocr = engine.text_cache_fingerprint_inputs()
        expected = text_settings_fingerprint(
            text_length=extractor.target_length,
            extraction_mode=extractor.text_extraction_mode,
            head_ratio=extractor.head_ratio,
            extraction_pages=extractor.extraction_pages,
            extractor=extractor.extractor_name,
            min_sufficient_text=min_sufficient_text,
            max_text_read_size=(
                max_text_read_size if max_text_read_size is not None else get_max_text_read_size()
            ),
            ocr_lang=ocr.ocr_lang,
            ocr_dpi=ocr.ocr_dpi,
            ocr_psm=ocr.ocr_psm,
            ocr_enhanced=ocr.ocr_enhanced,
            use_mutool=ocr.use_mutool,
            ocr_head_pages=ocr.ocr_head_pages,
            ocr_tail_pages=ocr.ocr_tail_pages,
            subprocess_timeout=ocr.subprocess_timeout,
            mutool_path=ocr.mutool_path,
        )
        assert key.settings_fingerprint == expected
        return key.settings_fingerprint

    @pytest.mark.asyncio
    async def test_min_sufficient_text_change_changes_settings_fingerprint(
        self, tmp_path: Path
    ) -> None:
        """The sufficiency threshold gates OCR fallback, so it must ride the key.

        Under the low threshold a file's primary text is cached as sufficient;
        raising the threshold must force re-extraction (which may produce OCR
        text) instead of serving the row keyed under the old threshold.
        """
        engine = OCREngine(use_mutool=False, silent=True, ocr_lang="eng")
        first = await self._fingerprint_for(tmp_path, engine, min_sufficient_text=100)
        second = await self._fingerprint_for(tmp_path, engine, min_sufficient_text=5000)
        assert first != second

    @pytest.mark.asyncio
    async def test_max_text_read_size_change_changes_settings_fingerprint(
        self, tmp_path: Path
    ) -> None:
        """The plain-text read cap truncates produced text, so it must ride the key."""
        engine = OCREngine(use_mutool=False, silent=True, ocr_lang="eng")
        first = await self._fingerprint_for(tmp_path, engine)
        with patch("renai.processors.text_extractor.get_max_text_read_size", return_value=500000):
            second = await self._fingerprint_for(tmp_path, engine, max_text_read_size=500000)
        assert first != second

    @pytest.mark.asyncio
    async def test_psm_change_changes_settings_fingerprint(self, tmp_path: Path) -> None:
        first = await self._fingerprint_for(
            tmp_path, OCREngine(use_mutool=False, silent=True, ocr_lang="eng", psm=3)
        )
        second = await self._fingerprint_for(
            tmp_path, OCREngine(use_mutool=False, silent=True, ocr_lang="eng", psm=6)
        )
        assert first != second

    @pytest.mark.asyncio
    async def test_head_pages_change_changes_settings_fingerprint(self, tmp_path: Path) -> None:
        first = await self._fingerprint_for(
            tmp_path, OCREngine(use_mutool=False, silent=True, ocr_lang="eng", head_pages=5)
        )
        second = await self._fingerprint_for(
            tmp_path, OCREngine(use_mutool=False, silent=True, ocr_lang="eng", head_pages=9)
        )
        assert first != second
