# CLI Reference

This reference documents every `renai` command, option, operating mode, fallback strategy, and exit code.

> Return to the [README](../README.md) or browse the [Documentation Index](index.md).

## Commands Overview

| Command | Purpose |
| :--- | :--- |
| `renai process [DIRECTORY]` | Rename, organize, copy, or evaluate files in a directory (default: `.`). |
| `renai evaluate [DIRECTORY]` | Benchmark multiple providers and models from `eval_models.toml` on sample files. |
| `renai init` | Run the interactive setup wizard to configure providers, API keys, and settings. |
| `renai providers` | Display configured LLM providers and their default models. |
| `renai cache` | Clear cached text, metadata, and OCR debug files (and reset corrupt `cache.db`). |
| `renai undo` / `renai undo-last` | Revert file moves and renames from the most recent run. |

Global option:

- `--version`, `-v`: Show the installed renAI version (`2.5.0`) and exit.

---

## `renai process`

```bash
renai process [DIRECTORY] [OPTIONS]
```

Processes supported files in `DIRECTORY` (defaults to the current working directory `.`).

### Operating Modes (`--mode` / `-m`)

| Mode | Behavior | Destructive? | Undo Recorded? |
| :--- | :--- | :---: | :---: |
| `rename` (default) | Renames files in place inside their current directory. | Yes | Yes |
| `organize` | Renames and moves files into root-level category folders (images go into `Images/`). | Yes | Yes |
| `copy` | Writes a renamed copy next to the original; keeps the source file untouched. | No | No |
| `evaluate` | Extracts metadata and logs results without moving, renaming, or quarantining files. | No | No |

### Supported File Formats

- **Documents**: `.pdf`, `.epub`, `.mobi`
- **Office documents**: `.docx`, `.pptx`, `.xlsx` (converted via MarkItDown; 50 MiB size guard)
- **Plain text**: `.txt`, `.md`
- **Images** (when `--rename-images` is enabled): `.jpg`, `.jpeg`, `.png`, `.gif`, `.bmp`, `.webp`, `.tiff`, `.tif`,
  `.heic`, `.heif`

Symlinks are skipped during extraction to prevent arbitrary file reads.

### All Options for `renai process`

| Option | Type / Values | Default | Description |
| :--- | :--- | :--- | :--- |
| `--mode`, `-m` | `rename`, `organize`, `copy`, `evaluate` | `rename` | File operation mode. |
| `--provider`, `-p` | Text | `app_settings.provider` (`deepinfra`) | LLM provider name. |
| `--model` | Text | Provider default | Override the text LLM model name. |
| `--workers`, `-w` | Integer (`1..32`) | `app_settings.workers` (`4`) | Concurrent async workers. |
| `--recursive` / `--no-recursive` | Flag | `app_settings.recursive` (`true`) | Recurse into subdirectories. |
| `--dry-run` | Flag | `false` | Simulate without renaming, moving, or quarantining files. |
| `--update-metadata` | Flag | `false` | Bypass metadata cache and force fresh LLM extraction. |
| `--fallback-mode` | `ocr`, `vision`, `move` | From settings (`none` -> OCR) | Strategy when text extraction is insufficient. `none` is rejected on the CLI. |
| `--move-scan-failures` | Flag | `app_settings.move_scan_failures` (`false`) | Move files that fail fallback extraction to `Scan_Failures/`. |
| `--extractor` | `pymupdf`, `pdfplumber`, `pypdf`, `pypdfium2` | `app_settings.extractor` (`pymupdf`) | PDF text extraction backend. |
| `--text-length` | Integer (`100..100000`) | `app_settings.text_length` (`10000`) | Target character budget sent to the LLM. |
| `--text-extraction` | `head-tail`, `regular` | `app_settings.text_extraction` (`head-tail`) | Sampling strategy for extracted text. |
| `--extraction-pages` | Integer (`>= 1`) | `app_settings.extraction_pages` (`10`) | Max pages read per side in document extraction. |
| `--ocr-enhanced` / `--no-ocr-enhanced` | Flag | `app_settings.ocr_enhanced` (`false`) | Enable OpenCV image preprocessing and higher DPI (`ocr_enhanced_dpi`). |
| `--use-mutool` / `--no-mutool` | Flag | `app_settings.use_mutool` (`false`) | Render PDF pages via `mutool` during OCR fallback. |
| `--mutool-path` | Text | `app_settings.mutool_path` (`mutool`) | Path or executable name for `mutool`. |
| `--debug-ocr` | Flag | `app_settings.debug_ocr` (`false`) | Save preprocessed OCR debug images in `ocr_debug/`. |
| `--rename-images` | Flag | `app_settings.rename_images` (`false`) | Enable vision-based renaming for image files. |
| `--exif` | Flag | `app_settings.exif` (`false`) | Include EXIF capture date in image filenames when present. |
| `--vision-provider` | Text | `app_settings.vision_provider` | Provider used for vision fallback and image renaming. |
| `--vision-model` | Text | `app_settings.vision_model` | Vision-capable model name for vision operations. |
| `--vision-max-pages` | Integer (`1..10`) | `app_settings.vision_max_pages` (`3`) | Max sampled pages for PDF vision fallback. |
| `--benchmark` | Flag | `false` | Benchmark PDF extractors on the first `benchmark_sample_count` files (default: `3`). |

### Fallback Mode Interaction Matrix

| Flags | Documents (PDF/EPUB/Office/Text) | Images |
| :--- | :--- | :--- |
| Default (no vision/images) | Text extraction -> OCR fallback if insufficient | Skipped |
| `--fallback-mode vision` | Text extraction -> Vision LLM fallback (no OCR) | Skipped |
| `--fallback-mode move` | Text extraction -> Move insufficient PDFs/docs to `Needs_Scan/` | Skipped |
| `--rename-images` | Text extraction -> OCR fallback if insufficient | Vision LLM rename |
| `--fallback-mode vision --rename-images` | Text extraction -> Vision LLM fallback (no OCR) | Vision LLM rename |

> **Vision startup guard:** When `--fallback-mode vision` or `--rename-images` is active, renAI checks
> `vision_provider`/`vision_model` at startup and validates vision capability against the `models.dev` catalog. If the
> model is unconfigured or explicitly marked as non-vision-capable, the command exits with status `1`. If the entire
> `models.dev` catalog is unavailable, the guard passes without verification and the pre-run warning panel shows an
> explicit unverified-vision row naming the effective vision model.

---

## `renai evaluate`

```bash
renai evaluate [DIRECTORY] [--provider PROVIDER] [--workers N]
```

Runs competitive metadata extraction across models listed in `eval_models.toml` without modifying or moving files
(`move_scan_failures`, `skip_ocr_checks`, and `move` fallback are forcibly disabled). Results are written to
`evaluation.log` in the application data directory.

| Option | Default | Description |
| :--- | :--- | :--- |
| `DIRECTORY` | `.` | Directory containing sample files. |
| `--provider` | All configured | Filter evaluation to a single provider from `eval_models.toml`. |
| `--workers` | `app_settings.workers` (`4`) | Concurrent workers (`1..32`). |

---

## `renai init`

```bash
renai init
```

Launches the interactive setup wizard:

1. Copies `*.default.toml` reference files into the user configuration directory.
2. Prompts for providers, API keys (validated via a lightweight models-list check), and models from `models.dev`.
3. Checks whether `tesseract` and `mutool` are available on `PATH`.
4. Optionally configures concurrency and fallback settings.
5. Atomically merges and saves `settings.toml` and `secrets.toml` (`0o600` permissions).

---

## `renai providers`

```bash
renai providers
```

Prints a table of registered providers and their `default_model` from `settings.default.toml` and `settings.toml`.

---

## `renai cache`

```bash
renai cache [--yes | -y]
```

Clears `text_cache`, `metadata_cache`, legacy file caches, and `ocr_debug/`. If `cache.db` is corrupt, removes and
recreates it cleanly and `VACUUM`s the store. Pass `--yes` (`-y`) to skip the confirmation prompt on interactive
terminals.

---

## `renai undo` / `renai undo-last`

```bash
renai undo
renai undo-last
```

Reverts file moves and renames from the newest `run_id` in `undo_journal.jsonl` (up to the most recent 100 runs are
retained; legacy `undo_history.json` is read as a fallback). Existing destination files are never overwritten; conflicts
are skipped with a warning, and missing or failed entries increment failure counts and exit with status `1`.

---

## Default Filename Patterns

When no matching `folder_rules.toml` template applies, renAI generates filenames with the following patterns (empty
segments are omitted automatically, and lengths are bounded by `max_filename_length`):

- **Documents (text extraction):**
  `Title -- Subtitle -- Series #Vol -- 'Edition' -- Author -- (Year).ext`
  (If only `volume` is present without `series`, it renders as `Vol. <volume>`.)
- **Documents (vision fallback):**
  `Title -- Series #Vol -- Author -- (Year) -- (Language).ext`
- **Images (vision mode):**
  `Description -- [YYYY-MM-DD] -- (Language).ext` (EXIF date bracket included only with `--exif`)

---

## Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Success (all processed files succeeded, or command completed normally). |
| `1` | Setup/configuration error, rejected CLI flag, cancelled confirmation prompt, any failed file in `renai process`, or failed revert in `renai undo`. |
| `130` | Interrupted by user (`Ctrl+C` / `SIGINT`) during `renai process` (prints processed count and undo hint) or `renai evaluate` (prints `Evaluation cancelled.`). |
