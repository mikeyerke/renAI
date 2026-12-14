# renAI — AI-Powered Document and Image Organizer

[![CI](https://github.com/ozgurulukir/renAI/actions/workflows/ci.yml/badge.svg)](https://github.com/ozgurulukir/renAI/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.6.0-cyan.svg)](CHANGELOG.md)

## About

**renAI** is an async-first Python CLI tool that automatically renames and organizes digital files (PDF, EPUB, MOBI,
Office documents, plain text, and images) using Large Language Models (LLMs) and Optical Character Recognition (OCR).

Files downloaded from archives, scanners, or cameras often arrive with cryptic or inconsistent names. renAI extracts
structured metadata (`title`, `subtitle`, `author`, `year`, `category`, `language`, and more) via text extraction, OCR, or
multimodal vision models, validates it against strict Pydantic schemas, and produces clean, searchable filenames.

It is built for researchers, digital library maintainers, and anyone managing large document or photo collections—supporting
both cloud providers (DeepInfra, OpenRouter, OpenAI, and `models.dev` catalog providers) and private local servers
(Ollama, LM Studio, LocalAI).

---

## Quickstart

### Prerequisites

1. **Python 3.12+**

2. **[uv](https://docs.astral.sh/uv/)** (recommended package manager)

3. **Tesseract OCR** (required for OCR fallback on scanned PDFs) —
   [Windows builds](https://github.com/UB-Mannheim/tesseract/wiki/Tesseract-at-UB-Mannheim), or:

   ```bash
   # Ubuntu / Debian
   sudo apt-get install tesseract-ocr

   # macOS
   brew install tesseract
   ```

4. **mutool (Optional)** — part of [MuPDF](https://mupdf.com/releases/index.html) (`mupdf-tools` on Debian/Ubuntu) for
   high-quality PDF page rendering.

### Install

```bash
git clone https://github.com/ozgurulukir/renAI.git
cd renAI
uv sync --all-extras
```

To run `renai` globally from any directory (editable install with optional PDF extractors):

```bash
uv tool install -e ".[pdf-extra]"
```

### Configure & Run Your First Batch

1. Run the interactive setup wizard to choose a provider, validate your API key, and generate config files in your OS
   data directory (`~/.local/share/renAI` on Linux, `~/Library/Application Support/renAI` on macOS,
   `%LOCALAPPDATA%\renAI` on Windows):

   ```bash
   uv run renai init
   ```

2. Preview non-destructively with `--dry-run`, or keep originals intact with `--mode copy`:

   ```bash
   uv run renai process "/path/to/books" --mode rename --dry-run
   uv run renai process "/path/to/books" --mode copy
   ```

3. Rename in place or organize into category subfolders:

   ```bash
   uv run renai process "/path/to/books" --mode rename
   uv run renai process "/path/to/books" --mode organize
   ```

---

## Features

Ordered from core capabilities to advanced workflows:

| Category | Capabilities |
| :--- | :--- |
| **Multi-Format Extraction** | Reads `.pdf`, `.epub`, `.mobi`, `.docx`, `.pptx`, `.xlsx`, `.txt`, and `.md` (plus `.jpg`, `.png`, `.webp`, `.heic`, etc. with `--rename-images`). |
| **Operating Modes** | `rename` (in place), `organize` (move into category folders), `copy` (non-destructive renamed copy), and `evaluate` (side-effect-free model testing), plus `--dry-run` and `renai undo`. |
| **Multiple PDF Backends** | Choose between `pymupdf` (default), `pdfplumber`, `pypdf`, and `pypdfium2`, or compare them with `--benchmark`. |
| **Smart Head-Tail Sampling** | Reads the start and end of documents (`head_ratio = 0.7`) to capture titles, copyright pages, and ISBNs while skipping body text. |
| **OCR & Vision Fallbacks** | Automatically falls back to local Tesseract OCR (`--fallback-mode ocr`, with optional `--ocr-enhanced` and `--use-mutool`), a vision LLM (`--fallback-mode vision`), or quarantine (`--fallback-mode move`). |
| **Two-Pass Refinement & SSoT** | Validates LLM JSON against Pydantic `BookMetadata`/`ImageMetadata` schemas and runs a context-free "Senior Editor" pass when title/author need refinement (`refine_metadata = "auto"`). |
| **SQLite WAL Caching** | SHA256-keyed text and metadata caches (`cache.db`) with provenance validation, schema/prompt fingerprints, and request deduplication. See [Caching Strategy](docs/CACHING_STRATEGY.md). |
| **Custom Categories & Folder Rules** | Define per-language categories in `categories.toml` and per-folder category overrides or custom filename templates in `folder_rules.toml`. |
| **Async Concurrency & Rate Limiting** | `asyncio`-based pipeline with configurable worker limits (`1..32`), token-bucket RPM rate limiting, and exponential backoff. |

### Default Naming Patterns

- **Documents (text extraction):** `Title -- Subtitle -- Series #Vol -- 'Edition' -- Author -- (Year).ext`
  *(Missing fields are omitted; bare volume renders as `Vol. <volume>`.)*
- **Documents (vision fallback):** `Title -- Series #Vol -- Author -- (Year) -- (Language).ext`
- **Images (`--rename-images`):** `Description -- [Date] -- (Language).ext` *(`[Date]` included with `--exif`)*

---

## Documentation

Full guides and reference material live in [`docs/`](docs/index.md):

- **[CLI Reference](docs/cli-reference.md)** — All commands (`process`, `evaluate`, `init`, `providers`, `cache`, `undo`), flags, fallback matrix, and exit codes.
- **[Configuration Reference](docs/configuration.md)** — Layered TOML settings, environment variables (`RENAI_*` and API keys), `categories.toml`, `folder_rules.toml`, and `eval_models.toml`.
- **[How-to Guides](docs/guides.md)** — Vision vs. OCR workflows, image renaming, local LLMs (Ollama / LM Studio), token tuning, and benchmarking.
- **[Caching Strategy](docs/CACHING_STRATEGY.md)** — Cache key grammar, provenance checks, invalidation, and troubleshooting.
- **[Privacy & Data Retention](docs/PRIVACY.md)** — What leaves your machine, local-only setup, and compliance checklists.
- **[Development Insights](docs/insights.md)** — Architectural lessons and design rationale.

---

## Safety & Limitations

- **Back up before destructive runs:** `rename` and `organize` modify filenames and locations. Test first with `--dry-run` or `--mode copy`.
- **Undo scope:** `renai undo` reverts the newest run recorded in `undo_journal.jsonl` (up to 100 runs retained). `--mode copy` and `--dry-run` do not modify source files and are not added to undo history.
- **Organize layout:** `--mode organize` moves files from subdirectories into root-level category folders (`Images/` for images); empty subdirectories may remain.
- **Local model sizing:** Models under ~7B parameters often struggle to produce valid structured JSON reliably.
- **Security:** See [SECURITY.md](SECURITY.md) for API key precedence, the `CUSTOM_API_KEY="not-required"` sentinel warning, and vulnerability reporting.

---

## Architecture

```text
src/renai/
├── cli.py                   # Typer CLI entry point and command mapping
├── exceptions.py            # RenAIError exception hierarchy
├── logging_config.py        # stdlib logging (stderr / JSON formatter) + excepthook
├── cache/
│   ├── manager.py           # SQLite WAL text & metadata cache + legacy fallback
│   └── middleware.py        # Typed MetadataRequest & single-flight cache decorator
├── config/
│   ├── settings.py          # AppSettings & ProviderSettings (pydantic-settings)
│   ├── constants.py         # Pure platformdirs paths, default categories, TOML defaults
│   ├── paths.py             # Settings-backed accessors (kept out of constants to break the cycle)
│   ├── providers.py         # API key precedence, categories & eval_models loaders
│   ├── folder_rules.py      # Per-folder category/template rules & signatures
│   ├── directories.py       # Secure app directory initialization
│   └── *.default.toml       # Factory default configuration files
├── engines/
│   ├── llm.py               # Two-pass extraction/refinement facade
│   ├── llm_transport.py     # HTTP client, rate limiting, retry/backoff classification
│   ├── prompts.py           # Prompt composition & closing-tag neutralisation
│   ├── json_repair.py       # Pure JSON cleanup/parse helpers
│   ├── metadata_validator.py # Schema/category validation & fallback selection
│   ├── ocr.py               # Tesseract + OpenCV preprocessing engine
│   └── render.py            # PageRenderer seam (mutool & PyMuPDF backends)
├── extractors/              # PDF backends (pymupdf, pdfplumber, pypdf, pypdfium2)
├── file_ops/
│   ├── operations.py        # Root-bounded move/copy, collision evasion, undo journal
│   └── organizer.py         # Per-directory locked FileOrganizer
├── filename/builder.py      # Metadata-to-filename builders & template renderer
├── messages/                # Centralized user-facing strings & error hints
├── models/                  # Pydantic SSoT schemas (BookMetadata, ImageMetadata, ProcessingConfig)
├── processors/
│   ├── orchestrator.py      # Pipeline runner: setup, collection, execution, teardown
│   ├── terminal_ui.py       # Status display, final & evaluation summaries
│   ├── benchmark.py         # Extractor benchmark mode
│   ├── evaluation_log.py    # Per-run buffered evaluation-log object
│   ├── book.py              # Unified document & image processing coordinator
│   ├── text_extractor.py    # Format routing, caching & quarantine handling
│   ├── visual.py            # PDF page sampling & image preprocessing for vision
│   ├── setup.py / setup_steps.py / model_catalog.py  # Interactive init wizard
└── prompts/                 # Modular .txt prompt templates
```

---

## Development & Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for branch, PR, and setup details.

```bash
# Run tests with coverage (CI enforces >= 90%)
uv run pytest tests/ -v --cov=src/renai --cov-report=term-missing

# Lint, format check, and type check (matching CI)
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run pyright src/renai

# Markdown lint
rumdl check .
```

---

## License

MIT License — see [LICENSE](LICENSE).

## Support

- **Bug reports & feature requests**: Open an issue on [GitHub Issues](https://github.com/ozgurulukir/renAI/issues)
- **Security vulnerabilities**: Follow [SECURITY.md](SECURITY.md) (email: `ozgur.ulukir@gmail.com`)
