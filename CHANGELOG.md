# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The `process` vision-model guard now derives everything from the built `ProcessingConfig` (the documented SSoT): the `is_vision_required` predicate and the effective vision provider/model pair come from the config instead of being re-resolved from CLI flags. The effective vision provider/model are now resolved on `ProcessingConfig` itself (`effective_vision_provider` / `effective_vision_model`), one source of truth shared by the CLI guard, the warning panel, and `setup_engines`. Consequence (accepted): configuration errors — including an invalid settings `fallback_mode` — now surface before the vision-guard abort.
- `BookProcessor` and `VisualProcessor` now read engine identity (`provider`, `model`, `vision_provider`, `vision_model`) live from the attached engines as read-only properties instead of constructor snapshots, and `VisualProcessor` no longer accepts `provider`/`model` constructor arguments (it never read them). External code that assigned those attributes or passed those kwargs must read/configure the engine instead.

### Fixed

- Overlapping in-process pipeline runs no longer attribute undo journal entries to whichever run started last: the undo run id now travels in a context variable scoped inside `run_pipeline`, so `renai undo` reverts exactly the intended run. A failed engine setup also no longer leaves a stale run id attached to the caller's context.
- A vision run whose models.dev catalog could not be loaded now shows an explicit "could not be verified" warning row naming the effective vision model. Previously that row was unreachable (it keyed on the unsupported verdict, which the guard already aborts on), so catalog failures passed silently. A model that is merely unlisted in a loaded catalog keeps the silent treatment (deliberately unknown, not unverified).
- The models.dev catalog loader now logs a one-time WARNING when a fetch fails and no usable cache (fresh or stale) exists, so degraded capability lookups are visible rather than silent.
- `renai evaluate` now exits with code 130 on Ctrl+C, matching `renai process` and the repo-wide "cancelled is a failure" convention (issue #257), instead of 0.
- Text cache keys now fingerprint `min_sufficient_text` and `max_text_read_size`, so changing either re-extracts instead of serving stale text (one-time text-cache invalidation on upgrade).
- `process` no longer crashes with a raw `ValueError` traceback when `fallback_mode` in settings is invalid while a valid `--fallback-mode` CLI flag is given; it now shows the friendly setup-failed panel like other config errors.

### Deprecated

- `log_evaluation_result` now emits `DeprecationWarning` on every call; use a run-scoped `EvaluationLog` instead. The shim keeps its write-immediately behavior and is removed in the next major release (issue #332).

### Changed

- Evaluation-log batches are now written as a single buffered payload per flush, so typically-sized batches do not interleave with another process's batch on local filesystems (batches larger than the write buffer may split); the concurrency contract is documented in `docs/CACHING_STRATEGY.md` (issue #334).

### Fixed

- The per-root SQLite connection store registry is now LRU-bounded at 64 roots, so abandoned cache roots (e.g. per-test temporary directories) no longer keep an open connection alive for the whole process lifetime (#337). A root in continuous use is always most-recently-used and keeps its single persistent connection; eviction closes a connection only while holding the evicted root's per-root lock, so no in-flight operation is interrupted.
- The per-root cache lock registry is now weak-valued, so locks for abandoned cache roots (e.g. per-test temporary directories) are collected instead of accumulating for the process lifetime. `Cache.read_metadata` regained typed `@overload`s so `pyright` narrows the result to the passed `model_class`, matching the module-level `read_metadata_cache` helper (issue #333).

## [2.6.0] - 2026-12-02

### Changed

- The `undo-last` command is now hidden from `--help` (it remains a working backward-compatibility alias for `undo`, which keeps its description).
- **Config import cycle (#312)**: settings-backed accessors moved from `config/constants.py` to `config/paths.py`. `constants.py` now has no settings import (direct or deferred), so `settings -> constants` is a one-way dependency. Existing `renai.config` re-exports are unchanged.
- Missing-source failures from the exported `safe_move_file` / `safe_copy_file` now raise `MissingSourceError`, a `FileOperationError` that also subclasses `FileNotFoundError` (and `OSError`), so downstream `except FileNotFoundError` / `except OSError` callers keep working. The contract and migration guidance are documented in `docs/file-operations-api.md`; `file_path` metadata is preserved.
- **Cache subsystem (#310)**: `renai.cache.manager.Cache(cache_root)` is now the deep interface (`read_text`, `write_text`, `read_metadata`, `write_metadata`, `clear`). SQLite handling, pruning, legacy fallback, and corruption reset are private; the existing module-level functions delegate to it, so callers keep working. Instances rooted at different directories hold independent database and legacy-file state.
- **LLMEngine decomposition (#311)**: transport (client, rate limiting, retry/backoff) moved to `engines/llm_transport.py`, prompt composition to `engines/prompts.py`, JSON repair to `engines/json_repair.py`, and schema/category validation to `engines/metadata_validator.py`. `LLMEngine` keeps its method surface as thin delegates, and all three extraction entry points share one `_ensure_api_key()` guard. Retry semantics now have an injected `sleep` seam so tests never wait.
- **Orchestrator decomposition (#309)**: rendering moved to `processors/terminal_ui.py`, benchmark mode to `processors/benchmark.py`, and the buffered evaluation log to a per-run `EvaluationLog` object in `processors/evaluation_log.py`. The module-global buffer and its defensive per-run clear are gone, so concurrent or repeated programmatic pipeline runs no longer share state; writes to the same log file are still serialized across runs. `orchestrator.py` keeps thin wrappers for its previously exported names, including a deprecated `log_evaluation_result` shim.

### Fixed

- Log a warning when a settings file cannot be parsed during provider-registry recovery, instead of silently skipping it.
- Warn (once per run) when the vision-capability catalog lookup fails, so degraded vision guidance is visible instead of silent DEBUG-only.
- Consolidate the duplicated 50 MiB file-size caps into `config.constants` (`MAX_VISION_IMAGE_BYTES`, `MAX_OFFICE_BYTES`) so docs and behavior cannot diverge.
- Deduplicate the corrupt-provenance validation in the metadata cache into a shared `_pop_typed` helper with consistent warnings.
- A worker task crashing outside `BookProcessor`'s own catch-all no longer abandons sibling files: the loop records a failure for the crashing file (same shape as the catch-all) and the summary still renders; the blocking directory walk moves off the event loop.
- LLM text-path retry warnings and exhausted-retry errors now name the file being processed instead of a generic `document`, matching the vision path.
- The pre-run vision warning checks the vision model that will actually run vision instead of the text model.
- `RenAIError(cause=...)` sets `__cause__` so tracebacks chain; missing-source failures in file operations raise `FileOperationError` instead of a bare `FileNotFoundError`; quarantine moves pass root-boundary arguments like every other mover.
- A `TESSERACT_PATH` override pointing at a directory is rejected with a startup warning instead of breaking OCR at first call; OCR pipeline failures pair the error line with a DEBUG traceback.
- The evaluation-log flush serializes on its lock so racing flushes cannot double-write or strand entries; the benchmark sample count travels through `ProcessingConfig` instead of a call-time settings read.

### Chores & Docs

- Bumped `numpy` (2.4.4 → 2.5.5), `pydantic-settings` (2.14.2 → 2.16.3), `pdfplumber` (0.11.9 → 0.11.11), `platformdirs` (4.9.4 → 4.14.8), and `openai` (3.58.0 → 3.59.0).
- Restructured `docs/` along Diátaxis lines, streamlined `AGENTS.md`, and documented the file-operations exception contract in `docs/file-operations-api.md`.
- Replaced wall-clock timing assertions in the cache, rate-limiter, and orchestrator suites with deterministic no-wait checks.

## [2.5.0] - 2026-11-28

### Added

- **Settings-Backed Defaults for LLM Transport and OCR Tuning (#218)**: hardcoded tunables are now validated `AppSettings` knobs: `llm_timeout` (120s, previously the SDK's implicit 600s — a **behavior change**, callers relying on a 10-minute LLM timeout must set `RENAI_LLM_TIMEOUT`), `llm_transport_max_attempts`, `llm_backoff_initial/max`, `ocr_workers` (now follows `workers` instead of being pinned to 4), `ocr_dpi` / `ocr_enhanced_dpi` (150/300), `ocr_head_pages` / `ocr_tail_pages` (5/3), `ocr_psm` (3). Also: models.dev cache TTL enforced (24h, stale cache kept as offline fallback), unified collision suffix width, and benchmark extractor list derived from the extractor registry.
- **Fail-Fast Prompt Loading (#239)**: Fail fast on missing or empty prompt templates (`prompts/*.txt`) and include provider/model context in retry logs.
- **Per-File Failure Summary & Exit Code (#274)**: Print a "Failed Files" table with per-file failure reasons after the summary panel outside `--dry-run` mode, and exit with status `1` when any file fails in `renai process`.
- **Buffered Live Console Logging (#275, #276)**: `_LiveAwareStderrHandler` buffers stderr log records while the Rich `Live` progress display is open and replays them concisely after it closes (`httpx2` silenced; full tracebacks emitted only at `RENAI_LOG_LEVEL=DEBUG`).

### Changed

- **Single config population path restored (#219 follow-up, #220)**: the #218 OCR/LLM transport knobs (`ocr_workers`, `ocr_dpi`, `ocr_enhanced_dpi`, `ocr_head_pages`/`ocr_tail_pages`, `ocr_psm`, `llm_rpm_limit`, and the full `LLMCallPolicy` field set) are now `ProcessingConfig` fields mapped once in `from_app_settings`; `setup_engines` reads them from `config` only. A headless caller constructing a `ProcessingConfig` programmatically can now control every engine knob, and `run_pipeline`'s "no app_settings dependency" docstring is true again. `OCREngine` additionally takes `ocr_lang`/`subprocess_timeout` at construction and no longer reads the settings singleton on every tesseract call; the mutool page renderer resolves its subprocess timeout at construction too (same contract as `LLMCallPolicy`).
- **Logging unified on stdlib `logging` (#219)**: the unused structlog pipeline (configured but never used by any module) is removed together with the `structlog` dependency. `configure_logging` now configures the root stdlib logger; production JSON output is real (a `JsonFormatter` renders app log records as JSON lines on stderr). All modules log through named loggers (`logging.getLogger(__name__)`) instead of the root logger.
- **Lazy Package Root (#267)**: `renai/__init__.py` imports heavy submodules lazily via PEP 562 `__getattr__` so `import renai` no longer loads `openai`, `cv2`, or `pymupdf`; `pyproject.toml` reads package version dynamically from `src/renai/__init__.py`.
- **Non-Interactive Prompt & Cancellation Semantics (#268, #296)**: Skip confirmation prompts when stdin is not a TTY; on a TTY, only Enter or `y`/`yes` proceeds and cancellation exits non-zero. Enforce `1..32` bounds on `--workers` and `ProcessingConfig.workers`, and on mid-batch `KeyboardInterrupt` print processed/total counts with an undo hint and exit `130`.
- **Grounded Refinement & Retry Semantics (#262, #294)**: Refinement merges non-null fields without erasing first-pass findings, neutralizes closing XML tag sequences (`</document_content>`, `</initial_metadata>`), sets `max_retries=0` on `AsyncOpenAI` so `LLMEngine` owns retries with per-attempt rate limiting and capped `Retry-After` delays, and treats `llm_max_retries=0` as 1 attempt with 0 retries.

### Removed

- Dead code: `invalidate_cache_for_provider_model` (deleted the entire metadata table regardless of provider/model — misleading name, no callers), `VisualProcessor._convert_pdf_page_to_image_async` (superseded by the `engines.render` seam), `config.providers.get_providers`, `generate_cache_key`, and `_run_tesseract` (#219, #241).

### Fixed

- **CLI & Orchestrator UX (#234, #268, #274, #296)**: Defer CLI settings evaluation, add structured exception context, escape Rich markup on dynamic paths/names/models/run IDs/errors, skip destructive-mode warnings on `--dry-run`, isolate `ConfigurationError` per target in `renai evaluate`, give separate vision engines their own `AsyncRateLimiter`, reset benchmark status counters per extractor, install `sys.excepthook` explicitly in `cli.main()`, and flush evaluation logs in a `finally` block.
- **File Operations & Undo Journal (#236, #260, #295)**: Scope `undo_journal.jsonl` entries by run ID (with legacy fallback), unblock `renai undo` when destination files are missing and exit `1` on undo failures, drain identical-content moves to unique suffixed paths instead of leaving source files behind, harden cross-device (`EXDEV`) moves with `fsync` + `os.replace`, serialize per-destination directory locks, prevent `renai evaluate` from relocating files, and bound `undo_journal.jsonl` to the most recent 100 runs.
- **Cache Layer (#236, #240, #261, #295)**: Reuse a single persistent SQLite connection per cache root, include fallback mode and extraction/OCR settings in `TextCacheKey` fingerprints, persist prompt/schema version fingerprints and signed global categories on metadata rows, shield shared in-flight request owners during deduplication, reset corrupt `cache.db` cleanly in `renai cache clear`, and cap `text_cache`/`metadata_cache` at 5,000 rows each.
- **LLM, OCR, Extractors & Page Rendering (#235, #263, #291, #294)**: Propagate `LLMError`, preserve `<document_head>`/`<document_tail>` markers, normalize language names and region tags on `BaseMetadata.language`, use string-aware JSON repair, transcode unsupported vision image formats via Pillow, split head/tail OCR character budgets (70/30), stop `mutool` per-page retry storms after bulk failure, bound zoom before `get_pixmap` on oversized PDF pages, use `spawn` multiprocessing context for OCR preprocessing, route Office/plain-text extraction through sufficiency/quarantine checks with a 50 MiB size guard, and extract `PDFPlumberExtractor` pages lazily.
- **Filename Sanitization & Folder Rules (#237, #265, #292)**: Enforce UTF-8 byte-budget truncation (with post-truncation stripping), block Windows reserved names, validate template tokens strictly with `string.Formatter` (dropping only invalid templates), and case-fold macOS folder-rule prefixes.
- **Configuration, API Keys & Setup Wizard (#235, #241, #242, #264, #266, #292, #293)**: Support arbitrary catalog provider keys via `ProviderSettings` (`extra="allow"`) with secret redaction in `repr()`, enforce `environment > secrets.toml > settings.toml` precedence, merge user settings and `secrets.toml` non-destructively in `renai init` using atomic `0o600` temp files (`tempfile.mkstemp`), filter non-text/non-vision models accurately from `models.dev` with non-JSON fallback and provider-scoped vision matching, annotate `TOMLDecodeError` with the offending file path, and harden wizard prompt/URL/API-key validation.
- The per-file failure handler in `BookProcessor.process_file` now logs with `exc_info`, preserving tracebacks on the pipeline's main error path (#219).
- The Windows stdout UTF-8 re-wrap failure is debug-logged instead of silently swallowed (#219).

### Chores & Docs

- **CI, Packaging & Test Isolation (#214–#217, #267, #291)**: Bump GitHub Actions (`checkout`, `setup-python`, `setup-uv`, `codecov-action` v7), restrict workflow token permissions, enforce `--cov-fail-under=90` and `uv sync --frozen --group lint` in CI, allowlist `sdist` contents via `[tool.hatch.build.targets.sdist]`, isolate test directories to `tmp_path`, refactor `scripts/benchmark_script.py` to use `tempfile.TemporaryDirectory`, and add `.rumdl.toml` Markdown standards with refreshed documentation.
- **Dependencies**: Bump `openai` (`2.30.0` -> `3.58.0`), `pillow` (`12.2.0` -> `13.0.0`), `opencv-python` (`4.13.0.92` -> `5.1.0.95`), `pydantic-settings` (`>=2.7`, locked `2.14.2`), `cryptography` (`46.0.7` -> `50.0.0`), `urllib3` (`2.6.3` -> `2.8.0`), `anyio` (`4.13.0` -> `4.14.2`), `soupsieve` (`2.8.3` -> `4.0`), `markitdown` (`0.1.5` -> `0.1.9`), `pypdf` (`6.9.2` -> `6.21.4`), and `ruff` (`0.15.9` -> `0.17.6`).

## [2.4.0] - 2026-11-14

### Changed

- **`--fallback-mode none` Is Now Internal-Only (#196)**: The `none` fallback semantics disagreed across layers (CLI help advertised it, the docstring promised "no fallback", `BookProcessor` silently remapped it to OCR). `FallbackMode.NONE` is now a documented internal-only sentinel: the document pipeline remaps it to OCR (`BookProcessor._extract_document_metadata`) and `benchmark_extract` uses it to bypass fallback side effects. The CLI help no longer lists `none` as a selectable choice, and an explicit `--fallback-mode none` on the command line is rejected with a clear error. The `RENAI_FALLBACK_MODE` env/settings value `none` remains accepted as the sentinel and flows through unchanged.
- **Single LLM Call Policy (#191)**: Retry/backoff behavior and fallback category handling are unified in an injected `LLMCallPolicy`, replacing scattered per-call retry ladders in `LLMEngine`. All LLM calls now share one consistent retry ladder.

### Fixed

- **Vision Cache Provenance (#193)**: Metadata cache rows are now validated against the identity of the engine that actually *produced* them, not the engine the cache namespace was requested for. Under `--fallback vision`, a record produced by the text LLM is stored with its producing identity (`_prod_provider`/`_prod_model`) and stays a valid hit when only the vision model changes, while a change to the text model correctly invalidates it (previously a text-produced record was keyed/validated under the vision provider/model, so a text-model change served stale hits and a vision-model change spuriously re-extracted). The cache key itself no longer embeds provider/model (it is `doc/img` + file hash + vision suffix), and the request-flag ↔ instance-attribute duplication of the provider/model choice between `BookProcessor._build_metadata_request` and the cache middleware is gone — both engine identities now ride the `MetadataRequest` contract.
- **LLM HTTP Client Lifecycle (#190)**: Shared vision engines are no longer duplicated in teardown, HTTP clients are closed properly on shutdown, and schema-validation failures are surfaced in logs instead of vanishing.
- **Benchmark Times Extraction Only (#189)**: `renai evaluate` benchmark runs no longer count metadata-cache hits as extraction time, so benchmark numbers reflect real extraction work. The legacy benchmark contract is preserved and hardened.
- **Previously Unwired Settings Now Take Effect (#188)**: `ocr_lang`, `max_text_read_size`, and `subprocess_timeout` are wired through to `AppSettings` with typed settings accessors and `ocr_lang` validation. `BookMetadata.from_app_settings` overrides now actually override mapped fields.
- **Quarantine State Survives Extractor Swap (#182, #195)**: Insufficient-text quarantine decisions keep their run-state when the extractor is swapped mid-run, and file-extension handling is consolidated into a single registry with a `Quarantine` value object.
- Fixed a duplicated `_validate_cli_flags` call in `process_cmd`, and repaired the `benchmark_organize` script's patch targets after the middleware seam refactor (#183).

### Migration

- Metadata cache entries written by earlier versions are still readable: rows under the old provider/model-embedded key format are found via a legacy-key fallback and keep the old single-identity validation. Rows written from this version onward carry the producing-engine identity; no one-time invalidation is required when upgrading.

### Internal

- **Structured Cache Keys (#192)**: The path-as-key pseudo-API (`get_text_cache_path`/`get_metadata_cache_path` returning `Path` objects that callers passed back into read/write functions) was replaced with structured key types (`TextCacheKey`, `MetadataCacheKey`) and a single key-grammar owner in `cache/manager.py` (`_encode_text_key`, `_encode_metadata_key`, `_encode_legacy_metadata_key`). `read_metadata_cache_with_source` is renamed to `read_metadata_cache(key, model_class, cache_dir=None)`, and `MetadataRequest.cache_path` becomes `cache_key`. The metadata key grammar stays identity-free per #193 — provider/model ride the key only for legacy reads and row observability, never in the lookup key.
- **Single ProcessingConfig Path (#194)**: `ProcessingConfig` is populated once in `process_cmd`, and `BookProcessor` reads `self.config` instead of chasing scattered getters — removing a duplicated config-population path.
- **Unified stdlib Logging Paradigm (#199)**: Logging is consolidated on the standard-library logging paradigm across the codebase.
- **Page Rendering Seam (#186, #185)**: A `PageRenderer` seam now sits across the mutool and pymupdf backends; abandoned mutool temp files are cleaned on outer failure, cancellation leak windows in the mutool backend are closed, and vision sampling degrades per page when a batch render fails instead of losing the whole batch.
- **Refactor Sweeps (#179–#184)**: Shared refinement gate extracted into `LLMEngine._maybe_refine`; `BookProcessor` owns `TextExtractor` swapping; CLI builds `ProcessingConfig` once; the production-dead `read_metadata_cache` and write-only file-ops fields were deleted, keeping a single cache reader.

### Chores & Docs

- **Dependency Cleanup (#206, #197)**: Dropped `mypy`, `tomli`, and `requests`; the models.dev catalog fetcher uses `httpx`.
- **Repo Hygiene (#200, #208)**: Untracked scratch/plan artifacts, retired `okubeni.md`, consolidated history docs.
- **Docs (#198, #207, #213)**: All environment variables and API-key precedence are documented; fallback `none` wording aligned with the new internal-sentinel behavior.
- **CI (#212)**: Test job installs `mupdf-tools` so `mutool` characterization tests actually run.

## [2.3.2] - 2026-11-05

### Changed

- **Refinement Pass Cost Gate**: Added the `refine_metadata` setting (`"auto"` | `"always"` | `"never"`, default `"auto"`). The "Senior Editor" refinement pass is skipped when the initial extraction already produced a real title and author, cutting a full extra LLM call per well-extracted file; `"always"` forces it, `"never"` disables it. The gate applies uniformly to the text and vision extraction paths.
- **Durable Undo Journal**: The rewrite-in-place `undo_history.json` was replaced with an append-only `undo_journal.jsonl` — atomic persist via temp file + `os.replace`, tolerant of corrupt/torn lines, with the legacy `undo_history.json` still read as a fallback.
- **Folder Rules Now Key the Metadata Cache**: Cache entries are keyed with a rule signature (`rule_cache_signature`). Changing a folder rule's categories or templates invalidates stale cache rows for that folder instead of post-hoc clamping them, and rule-run records can no longer leak into global runs.
- **Corrupt Cache Database Fails Loud**: A `sqlite3.DatabaseError` on `cache.db` no longer masquerades as an ordinary cache miss and silently re-extracted every file at full cost via the superseded legacy JSON store. The read path now logs an error naming `cache.db` with a remediation hint and skips the legacy fallback; the write path logs that extraction results are not being cached.

### Fixed

- **Cache Hits Keep the Same Template**: The observed extraction source (text vs vision) is persisted with the cache entry, so a text-extractable PDF run with `--fallback vision` builds the same filename cold and cached instead of flipping between the doc and vision templates depending on cache warmth. Text-path metadata is also no longer written under the vision provider/model.
- **Broader API Backoff**: Retries now cover `APITimeoutError`, `APIConnectionError`, and 5xx `APIStatusError`; non-429 4xx client errors fail fast instead of stalling.
- **Undo Journal Is Best-Effort Again**: A journal write failure logs a warning instead of turning an already-successful move into a raised error, and `undo` counts an entry as reverted only when a file was actually moved back.
- Setup hardening: `ConfiguredProvider` fields are now required, preventing half-configured providers from slipping through the wizard.

### Internal

- Consolidated the safe move/copy safety preamble in `file_ops`, routed the last hardcoded CLI strings through `messages/` with normalized exit paths, and extracted the prompt-free model catalog mapping to `model_catalog.py`. Extensive new unit-test coverage (cache, config helpers, sanitization, OCR language handling).

## [2.3.1] - 2026-10-05

### Changed

- **Config Import Decoupling**: Removed the `renai.settings` backward-compat shim; all modules and tests now import settings from `renai.config`, making it the single import path for configuration.
- **CLI Framework Removed from Core**: `setup_engines` no longer imports or raises `typer.Exit` — it raises `ConfigurationError` instead, so the processing pipeline is usable as a library without the CLI framework. `cli.py` remains the single place that renders errors and exit codes.

### Fixed

- **Silent Setup Failures Now Loud**: An invalid `--provider` or a missing API key previously exited with code 1 and no message. Now a descriptive "Setup failed" panel names the provider, lists the available ones, and suggests `renai init`; the exit code is unchanged.
- **Ctrl+C Stops Evaluation Runs**: A KeyboardInterrupt during the processing loop is no longer swallowed — `renai evaluate` stops immediately instead of continuing with the next provider/model after cancellation. Process-mode cancel UX is unchanged (same message, exit 0).
- **Vision Misconfiguration Fails Fast**: When vision output is requested (`--fallback-mode vision` or `--rename-images`), an unknown vision provider, a missing vision API key, or no vision provider/model at all now fails at startup with a clear error instead of silently degrading to the text engine. Text-only runs with stale vision config still work.

### Security

- **Root-Boundary Enforcement Consolidated**: Path-traversal prevention moved out of `FileOrganizer` into `file_ops` as `ensure_within_root`. `safe_move_file` and `safe_copy_file` now validate destinations against an optional `root_dir` before any filesystem work (including dry runs), so every caller gets the same protection. Previously untested behavior is now covered by a dedicated test suite.

## [2.3.0] - 2026-10-05

### Added

- **Copy Mode Wiring**: `--mode copy` is now selectable from the CLI (`renai process ... --mode copy`). The renamed copy is written next to the original and the source file is left untouched; copy runs are not recorded in undo history (nothing to undo). (The copy-safe file operations shipped in 2.2.1; the CLI selection was missing.)

### Fixed

- **Move-Based Fallback Now Fires**: `--fallback-mode move`, `skip_needs_ocr`, and `--move-scan-failures` were all dead ends — `BookProcessor` never passed the fallback mode into `TextExtractor`, and the `skip_scan_files`/`move_scan_failures` flags had no consumers. Now: `--fallback-mode move` moves insufficient-text files to `Needs_Scan` (created on demand); `skip_needs_ocr = true` quarantines insufficient files to `Needs_Scan` instead of OCR-falling back; `--move-scan-failures` quarantines files where OCR also fails to `Scan_Failures`. Quarantine moves respect `--dry-run` (logged, not performed), are serialized per run to avoid same-name overwrite races, and are not recorded in undo history (the file is relocated, not renamed). Default `rename`/`organize` behavior (`ocr` fallback) is unchanged.
- **Vision Fallback No Longer Double-Falls-Back**: `--fallback-mode vision` now skips the extractor's OCR fallback (per the documented "text first, no OCR" semantics) instead of OCR-falling back and *then* trying vision; this also prevents a `skip_needs_ocr` quarantine from moving the file before vision could read it.
- **Benchmark Sampling**: `benchmark_sample_count` (default: 3) now actually limits benchmark runs to the first N files. The setting existed since 2.2.1 but benchmarks silently processed every detected file.
- Removed the dead `move_ocr_failures` setting (superseded by the now-working `move_scan_failures`; leftover user TOML keys are ignored).
- Corrected the cache error hint to reference the real `renai cache` command.

## [2.2.1] - 2026-09-21

### Added

- **Copy-Safe File Operations**: Added `safe_copy_file` with source-hash verification and copy-vs-move routing in `FileOrganizer`, preventing data loss on copy-like operations. (Note: a user-facing `--mode copy` CLI selection is not yet exposed; rename/organize paths still move files.)
- **Vision Fallback Page Cap**: Added `vision_max_pages` configuration (default: 3, range: 1-10) to control sampled pages during PDF vision extraction.
- **Per-Folder Rules**: Added `folder_rules.toml` support for folder-specific category restrictions and custom filename templates (`doc_template`, `vision_template`, `image_template`).
- **SQLite WAL Cache**: Persistent thread-safe SQLite WAL caching for extracted text and metadata with dry-run and undo support.
- **Dedicated Text & Vision Model Selection**: Separated configuration and auto-selection for text vs vision-capable models.

### Changed

- **Architecture Decoupling**: Consolidated `BookProcessor` configuration into `ProcessingConfig`, reducing constructor parameters and extracting file organization logic into `FileOrganizer`.
- **Explicit Metadata Request Contract**: Cleaned up caching middleware with explicit `MetadataRequest` dataclass.

### Fixed

- **Symlink Data Loss Prevention**: Prohibited extraction and OCR processing on symlinks to eliminate path manipulation and data loss risks.
- **`safe_copy_file` Robustness**: Handled pre-computed source hashes, duplicate file content skipping, collision evasion, and async execution offload.
- **LLM Rate Limit Backoff**: Restored exponential backoff retries exclusively to `RateLimitError`, preventing execution stall on general exceptions.
- **Exception Chaining**: Enforced explicit exception chaining (`from e`) across engines and setup steps.
- **Linter & Type Annotations**: Resolved Pyright typing in cache middleware and cleaned up Ruff lints across the codebase.

## [2.2.0] - 2026-06-10

### Added

- **Head-Tail Sampling**: Replaced proportional chunking with head-tail text extraction. PDF extractors now read pages procedurally from the start until `head_target` characters, then from the end until `tail_target` characters, controlled by `head_ratio` setting (default: 0.7, range: 0.3-0.9).
- **Centralized Messages Package**: All user-facing strings moved to `src/renai/messages/` organized by domain — `cli.py` (warnings, prompts, help texts), `orchestrator.py` (status, progress, summary), `setup.py` (wizard, preflight, save), `errors.py` (exception why/how-to-fix strings).
- **`head_ratio` Setting**: New `head_ratio` float setting in `settings.toml` replaces removed `mixed_chunk_count`. Controls the head/tail text split ratio for LLM metadata extraction.
- **Procedural PDF Extraction**: New `_extract_head_tail()` function reads pages one-by-one from start/end of document, stopping when target character count is reached. Avoids reading entire large PDFs unnecessarily.
- **`_build_document_prompt()`**: New method in `LLMEngine` that splits extracted text on `"\n---\n"` separator and wraps in `<document_head>` / `<document_tail>` XML markers for the LLM.
- **`FILE_NOT_FOUND_WHY` and `REN_AI_HOW`**: Added missing exception analysis constants to `messages/errors.py` for complete why/how coverage.

### Changed

- **Text Extraction Default**: `text_extraction` default changed from `"mixed"` to `"head-tail"`. The `"mixed"` value is silently normalized to `"head-tail"` for backward compatibility.
- **Logging to stderr**: All structlog and standard `logging` output now directed to `sys.stderr` instead of `stdout`, preventing interference with Rich Live progress display during file processing.
- **Processing diagnostics to DEBUG**: All `logging.info()` calls in the processing path (SSoT refinement, cache hits, OCR init, file moves, etc.) downgraded to `logging.debug()` to keep the terminal clean during Live progress display.
- **Progress layout**: Progress bar + stats panel moved above activity feed panel in the Live display for better visual hierarchy.
- **All PDF extractors updated**: PyMuPDF, PDFPlumber, PyPDF, and PyPdfium2 extractors now use `target_chars`, `head_ratio`, and `max_pages_per_side` parameters instead of fixed page counts.
- **OCR page sampling**: `_get_page_sampling()` in `OCREngine` changed from first 15 pages + mid + last 2 to first 5 head + last 3 tail pages.
- **Setup wizard messages**: All inline strings in `setup.py` and `setup_steps.py` now reference `messages.setup` constants (`Wizard.*`, `Preflight.*`, `Save.*`, `Provider.*`, `Settings.*`).
- **CLI messages**: All inline strings in `cli.py` now reference `messages.cli` constants (`Msg.Warn.*`, `Msg.Prompt.*`, `Msg.Info.*`).
- **Orchestrator messages**: All inline strings in `orchestrator.py` now reference `messages.orchestrator` constants (`Status.*`, `Progress.*`, `Summary.*`, `Benchmark.*`, `Eval.*`).
- **Error handler messages**: All inline strings in `logging_config.py` now reference `messages.errors` constants.

### Removed

- **`proportional_chunk_trim`**: Removed from `utils/__init__.py`, replaced by `head_tail_trim()`.
- **`mixed_chunk_count` setting**: Removed from settings; `head_ratio` replaces it.
- **`test_trimming.py` and `test_weighted_preservation.py`**: Removed; replaced by head-tail tests in `test_utils.py`.

### Fixed

- **Warning message audit**: Clarified rename/organize warnings, fixed panel border color (red → yellow), suppressed empty warning panel in evaluate mode, removed non-existent `--no-warnings` flag reference.
- **Double truncation bug**: Removed redundant `text[:text_length]` truncation in `LLMEngine` that was discarding head-tail text before it reached the LLM.

## [2.1.0] - 2026-06-09

### Added

- **API Key Validation**: Interactive setup wizard now automatically validates entered API keys against provider API endpoints (via a lightweight models list call). Catches authorization errors and prompts for the correct key in a loop.
- **Multiple Provider Configuration**: Enabled configuring multiple LLM providers and multiple models in a single interactive setup run.
- **Default Selection**: Prompts the user to pick the default provider and model at the end of the interactive setup.

### Changed

- **Wizard Maintenance Split**: Refactored `src/renai/processors/setup.py` by moving CLI prompt steps and style layouts into a separate module, `src/renai/processors/setup_steps.py`, to improve code readability and maintainability.
- **UI Contrast Enhancements**: Refined `questionary` Autocomplete dropdown menu contrast using custom `noreverse` styles to resolve accessibility issues in dark/light terminal environments.

## [2.0.1] - 2026-04-28

### Changed

- **Type checking enforcement**: Replaced `mypy ‖‖ true` with `pyright` as a hard CI gate. Fixed 22 pyright violations across `engines/ocr.py`, `processors/setup.py`, `config/__init__.py`, and `settings.py`.
- **Import shim elimination**: All production code now imports from `renai.config` instead of the backward-compat shim `renai.settings` (removed in v2.3.1).

### Removed

- **Dead code**: Removed `TextExtractor.get_needs_scan_files()` and its test file (`tests/test_text_extractor.py`). The `Needs_Scan` quarantine feature is complete without a polling function — users manually re-process files from that directory.

### Fixed

- **`cv2` type narrowing**: Added `TYPE_CHECKING` import guard and `assert cv2 is not None` in `OCREngine._deskew()` to resolve 19 `reportPossiblyUnboundVariable` pyright errors.
- **`setup.py` type error**: Annotated `config` dict as `dict[str, str | int]` to fix `reportArgumentType` when assigning worker count.
- **PIL threshold lambda**: Suppressed `reportOperatorIssue` on `image.point()` lambda in OCR threshold step.

## [2.0.0] - 2026-04-16

### Added

- **AsyncIO-First Architecture**: Complete refactoring of the entire processing pipeline to use native Python `asyncio`.
- **Concurrency Control**: Implemented `asyncio.Semaphore` based worker management (default: 4) for high-performance non-blocking I/O.
- **Async RPM Limiting**: Integrated `AsyncRateLimiter` at the engine level to ensure compliance with provider rate limits (Requests Per Minute) across concurrent tasks.
- **Ruff Modernization**: Migrated to Ruff for ultra-fast linting and formatting. Added `[tool.ruff]` and `[tool.ruff.format]` sections to `pyproject.toml`.
- **Global .editorconfig**: Standardized editor settings (indentation, line endings) across the project.
- **Improved Test Isolation**: Integration tests now use private temporary cache directories via patching to prevent cross-test interference.

### Changed

- **Async Caching**: Upgraded `CacheManager` to perform disk I/O using `asyncio.to_thread`.
- **Modern Typing**: Migrated to PEP 604 (`X | None`) across the core models.
- **Standardized Results**: Refined `ProcessingResult` to be the unified, typed output for all async operations.

### Fixed

- **Metadata Validation**: Resolved crashes in `BookMetadata` validation when handling `None` or messy LLM year outputs.
- **IDE Resolution**: Fixed `renai.settings` import paths in utility modules to resolve static analysis errors.

## [1.6.2] - 2026-04-10

### Added

- **Heuristic Parameterization**: Migrated 12+ hardcoded magic numbers (DPI, Quality, Thresholds) to `AppSettings`, allowing full user control via `settings.toml`.
- **Configurable Sanitization**: Added `max_filename_length` to settings, preventing path length issues while allowing flexibility for long titles.
- **Benchmark & Eval Sampling**: Centralized sampling counts for non-bulk modes and benchmarks to `benchmark_sample_count`.

### Changed

- **Default Extraction Mode**: Switched default `text_extraction` from `mixed` to `regular`. This prioritizes the first N pages for faster, more predictable extraction on standard documents.
- **Simplified LLM Truncation**: Unified `llm_truncation_limit` and `text_length` into a single setting to reduce configuration redundancy.

### Fixed

- **Docstring Integrity**: Resolved a syntax error in `text_extractor.py` caused by an unterminated docstring during extraction logic refactoring.
- **Circular Import Safety**: Implemented lazy imports and `TYPE_CHECKING` guards in `utils.py` to ensure stable initialization during `renai init`.

## [1.6.1] - 2026-04-10

### Added

- **Standalone Evaluation Command**: Replaced legacy `--eval-model` flag with a dedicated `renai evaluate` command for multi-provider testing.
- **Layered Configuration Architecture**: Formalized the 3-tier loading strategy (Internal -> Physical Default -> User) for categories and evaluation models to ensure maximum flexibility.
- **Unified Provider Registry**: Consolidated all provider settings into a structured `ProviderConfig` model within `AppSettings`.
- **Optional Chunking & Text Extraction**: Added `--text-extraction` (`mixed` or `regular`) and `--extraction-pages` to allow users to override hardcoded extraction depth and configure chunking semantics across all supported file types.

### Fixed

- **Test Suite Stability**: Resolved 30+ regressions in the configuration test suite by aligning mocks with the new tiered resolution logic.
- **Robust Accessors**: Hardened `get_default_model` and `get_api_key` to safely handle missing or partial provider data.
- **Initialization Ordering**: Fixed `NameError` risks in `settings.py` by reordering global instance creation.

## [1.6.0] - 2026-04-10

### Added

- **Zero-Code Defaults**: Implemented a dynamic configuration system where all baseline settings are stored in internal TOML files rather than hardcoded in Python.
- **Interactive Initializer**: New `renai init` command with a `rich`-powered interactive wizard for easy first-time setup.
- **Factory Default Pool**: Added `settings.default.toml`, `providers.default.toml`, and `eval_models.default.toml` to the package.
- **Standardized Windows Structure**: Enforced a flat `%LOCALAPPDATA%\renAI` path (removing nested `renAI/renAI` folders) by setting `appauthor=False`.

### Changed

- Migrated `AppSettings` and `ProviderSettings` to `pydantic-settings` with multiple source support (TOML, Env, Secrets).
- Refactored core engines (OCR, Vision, BookProcessor) to use dynamic setting accessors instead of static constants.
- Updated documentation (README.md and okubeni.md) to reflect the new configuration model.

## [1.5.1] - 2026-04-10

### [Added]

- **Robust Metadata Validation**: Implemented `field_validator` in `BookMetadata` to automatically sanitize noisy LLM outputs. It extracts digits from messy years (e.g., "2024 (E-book)") and converts placeholders like "Unknown", "N/A", or empty strings into proper `None` values.
- **Graceful Metadata Fallback**: Made the `title` field optional in the schema, allowing renaming to proceed with partial data (Author, Year) instead of failing the entire validation pass.

### [Changed]

- **Refined Filename Building**: Overhauled `build_book_filename` to dynamically assemble filename parts, ensuring that missing metadata fields do not result in dangling separators (e.g., `Title -- -- .pdf`) or empty parentheses.
- **Standardized missing data instructions**: Updated base and refinement prompts to explicitly instruct models to use JSON `null` for unknown fields, reducing schema validation failures.

## [1.5.0] - 2026-04-10

### [Added]

- **SSoT Metadata Architecture**: Implemented a Single Source of Truth for metadata using Pydantic models (`BookMetadata`, `ImageMetadata`). This eliminates raw dictionary access and ensures strict typing across the entire pipeline.
- **Typed Cache Layer**: Optimized `CacheManager` to support validated loading into Pydantic models, enabling model-first processing after retrieval.
- **Metadata Sanitization in Schema**: Centralized filename-safe category logic within the metadata models, reducing dependence on external utility functions.

### [Changed]

- **Strict Attribute Access**: Standardized the codebase to use attribute access (e.g., `metadata.title`) instead of index-based access (e.g., `metadata["title"]`), improving IDE support and runtime safety.
- **Global Test Synchronization**: Refactored the entire test suite (320+ tests) to use Pydantic models for mocks, test fixtures, and assertions, restoring 100% architectural consistency.
- **Modular Prompt Injection**: Enhanced the prompt system to automatically generate JSON schema examples directly from the Pydantic models, ensuring LLM outputs always match code expectations.

### [Fixed]

- **LLM Type Safety**: Resolved generic typing errors in `LLMEngine` by binding metadata completion to the `BaseMetadata` schema.
- **Category Slashing Logic**: Fixed inconsistencies in category sanitization for sub-directories in organizational mode.

## [1.4.0] - 2026-04-10

### [Added]

- **Unified Refinement Pass**: Standardized the 'Senior Editor' pass for both text and vision modes, ensuring consistent metadata quality regardless of the extraction strategy.
- **Modular Prompt Architecture**: Refactored `LLMEngine` to use shared, reusable prompt components (Security Warnings, Guidelines, Category Rules), eliminating redundancies and ensuring a single point of truth for prompt logic.

### [Changed]

- **Context-Free Refinement**: Optimized the secondary LLM pass by removing source text dependency. The model now refines metadata using only the initial JSON and its internal knowledge, reducing token usage by approximately 90%.
- **Pure TOML Categorization**: Removed hardcoded guiding notes from prompts to ensure categorization is strictly driven by the user's `categories.toml` file.

### [Fixed]

- **Version Synchronization**: Resolved a discrepancy where internal version strings were out of sync with project metadata.

## [1.3.1] - 2026-04-09

### [Added]

- **Dynamic Custom Categories**: Refactored `LLMEngine` to inject custom categories from `categories.toml` directly into LLM prompts using a `{category_table}` placeholder.
- **Improved Settings Support**: Added support for nested category structures in `categories.toml`, allowing separate category sets for documents and images.
- **Enhanced Image Naming**: Renamed the `title` metadata field to `description` for image renaming tasks to provide clearer, more descriptive filenames.

### [Changed]

- **Filename Normalization**: Removed category names from generated filenames in Vision and Image modes to ensure cleaner, more professional naming across all files.
- **Metadata-First Architecture**: Standardized the role of categories to be used exclusively for folder organization (`--mode organize`) and metadata storage rather than filename strings.
- **Strict Date Inclusion**: Ensured that dates are only included in image filenames when the `--exif` flag is explicitly passed, avoiding automatic date inclusion.
- **Test Suite Updates**: Refactored `test_config.py` and `test_filename_builder.py` to align with the new nested category structure and normalized filename formats.

## [1.3.0] - 2026-04-08

### [Added]

- **Architectural Refactoring**: Massive cleanup of `cli.py` and introduction of the `Orchestrator` pattern for better vertical slicing.
- **Improved Error UX**: New empathetic error handling that replaces silent `pass` blocks with descriptive logging and provides guidance instead of raw tracebacks.
- **Typer Modernization**: Upgraded all CLI parameters to use `Annotated` types and implemented global `@app.callback()` for initialization.

### [Changed]

- **Logic Extraction**: Heavy processing logic moved from `cli.py` to `src/renai/processors/orchestrator.py`.
- **Dependency Strategy**: Removed manual `check_requirements` in favor of standard virtual environment management.
- **Test Suite Alignment**: Updated test mocks and fixed broken imports in `tests/test_progress_bar.py` to support the new modular architecture.

## [1.2.0] - 2026-03-14

### [Added]

- **Unified Scan Failure Handling**: Introduced `--move-scan-failures` which unifies failure handling for both OCR and Vision fallbacks.
- **Improved Fallback Flexibility**: Replaced `--skip-needs-ocr` with a more flexible `--fallback-mode move` option (strategies: `none`, `ocr`, `vision`, `move`).
- **Standardized Terminology**: Consistently renamed "OCR Failure" to "Scan Failure" throughout the codebase and documentation to reflect the independent nature of fallback strategies.
- **Needs_Scan vs Scan_Failures**: Clarified directory structure with `Needs_Scan/` (for manual scanning) and `Scan_Failures/` (for failed processing).

### [Changed]

- **Centralized Logic**: Moved file-moving logic from `TextExtractor` to `BookProcessor` to prevent premature movement and ensure all fallback paths are exhausted.
- **Directory Naming**: Renamed `Needs_OCR` to `Needs_Scan` and `OCR_Failures` to `Scan_Failures`.
- **CLI Refinement**: Deprecated `--move-ocr-failures' in favor of`--move-scan-failures`.

### [Fixed]

- **Vision Fallback Block**: Fixed a bug where files were moved to failure folders prematurely, preventing Vision fallback from being attempted.
- **Terminology Inconsistencies**: Resolved mixed terminology (`ocr_failed` vs `vision_failed`) across multiple modules.

## [1.1.0] - 2026-03-13

### [Added]

- **Modern Python CLI** - Complete migration from argparse to Typer framework.
- **Pydantic Configuration** - Type-safe settings with `settings.py` using pydantic-settings.
- **Structured Logging** - Implemented using structlog with JSON output for production and colored console for development.
- **Environment Variables Support** - Full support with `.env.example` template and `RENAI_` prefix.
- **GitHub Actions CI/CD** - Automated testing with matrix testing (Python 3.10, 3.11, 3.12), coverage reporting, and linting.
- **Rich Terminal Output** - Colored output and progress bars for better UX.
- **New CLI Commands**: `renai process`, `renai providers`, `renai cache`, `renai version`.
- **Documentation Refinement**: Clarified Vision Mode flow (Text extraction first, then Vision fallback) in `README.md` and `okubeni.md`.

### [Changed]

- **CLI Entry Point**: Migrated from `main.py` to `cli.py` using Typer.
- **Configuration**: Migrated from `config.py` to `settings.py` using Pydantic.
- **Package Structure**: Now uses modern `src/renai` layout.
- **Project Metadata**: Version updated to 1.1.0.
- **Dependency Sync**: Unified `pyproject.toml` and `requirements.txt`.
- **Extraction Libraries**: Moved heavy PDF extractors (`pdfplumber`, etc.) to optional extras.

### [Fixed]

- **Broken Benchmark Scripts**: Fixed legacy imports and pathing in `scripts/benchmark_script.py` and `scripts/benchmark_organize.py`.
- **Dead Code Cleanup**: Removed unreferenced legacy files and obsolete imports.
- **Missing Dependencies**: Resolved runtime errors by adding `pydantic`, `structlog`, and `platformdirs`.

### [Removed]

- **Legacy Files**: `main.py`, `config.py` removed (replaced by `cli.py` and `settings.py`).

## [1.0.1] - 2026-03-11

### [Added]

- Added vision failure handling that moves failed files to the `OCR_Failures/` folder when using `--move-ocr-failures`.
- Added non-PDF file handling in vision mode that moves files to the `Needs_OCR/` folder when using `--skip-needs-ocr`.
- Added 15 new unit tests for `file_processor.py` to improve test coverage.
- Test coverage improved from 86% to 87%.
- `file_processor.py` coverage improved from 60% to 63%.
- All 296 tests passing (9 skipped).

### [Changed]

- Replaced deprecated `--multimodal` flag with `--vision` throughout the codebase and documentation.
- Removed legacy `--multimodal-provider` and `--multimodal-model` arguments in favor of unified `--provider` and `--model`.
- Removed `_get_vision_llm_engine()` method from `BookProcessor` - now uses `self.llm_engine` directly.
- Updated Turkish documentation (`okubeni.md`) to reflect current CLI arguments.
- Updated `--vision` mode description to clarify "fallback to vision" behavior.
- Enabled `--skip-needs-ocr` and `--move-ocr-failures` flags to work with `--vision` mode.

### [Fixed]

- Fixed mixed mode detection logic to use `args.rename_images` instead of `args.vision and args.rename_images`.
- Fixed vision fallback to handle failures like OCR failures by moving files to `OCR_Failures/` folder.
- Fixed non-PDF handling in vision mode to move files to `Needs_Scan/` folder when appropriate.
- Fixed `process_single_book_vision()` to use helper functions `_extract_text_no_ocr()` and `_extract_metadata_with_vision()`.
- Fixed undefined variables `vp` and `vm` in `file_processor.py vision processing code.
- Fixed unused `_cached_at` field in metadata cache that was written but never read.
- Fixed `cv2` possibly unbound error in `ocr_engine.py` by using lazy import pattern for OpenCV.

### [Removed]

- Removed unused imports (`builtins`, `call`, `PROVIDERS`) from `test_main.py`.
- Removed unused `typing.Any` import from `file_processor.py`.
- Removed unused `description` variable from image processing in `file_processor.py`.
- Removed unused `multimodal_provider` and `multimodal_model` parameters from `BookProcessor.__init__()`.

## [1.0.0] - 2026-03-11

### [Added]

- Initial release of renAI.
- AI-powered document and image organization using LLMs and OCR.
- Vision mode for processing PDFs with multimodal AI models.
- Image renaming support using vision-capable models.
- Multiple LLM provider support including DeepInfra, OpenRouter, and OpenAI.
- Metadata caching with provider-model awareness.
- EXIF date support for image filenames.
