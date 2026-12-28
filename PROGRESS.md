# Project Progress Log

## Current Status
- **Phase**: All six steps built and working (metrics → ML → RAG → MCP → dashboard + AI recommendations).
- **Dev environment**: WSL2 `Ubuntu` (26.04, Python 3.14.4), venv at `~/.venvs/code-ai`.
  - Calling `wsl` from Git Bash: prefix with `MSYS_NO_PATHCONV=1`, or Git Bash rewrites `/mnt/...` paths.
  - WSL `/tmp` does not survive between `wsl` calls; use `~/` for scratch outputs.
  - Through `wsl -- bash -c`, stdout/stderr ordering is unreliable and `$?` can come back wrong; redirect to a file to check.
- **Last Updated**: 2026-12-28

## Progress Changelog

### 2026-10-12 - Step 1: Project Scaffolding
- [x] Created directory structure:
  - `src/` (package, `__init__.py`) — home for decoupled modules
  - `tests/` (with `pytest.ini` setting `pythonpath = .` so `import src...` works)
  - `data/raw/`, `data/processed/`, `data/vector_store/` (git-ignored contents, `.gitkeep` placeholders)
  - `configs/config.yaml` — central config with placeholder sections per module
- [x] Added baseline `requirements.txt` (lower-bound pins; originally targeted the Windows `venv` on Python 3.13.9, now used with Python 3.14 in WSL).
- [x] Added `.gitignore` and `.env.example` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`).
- [x] `git init` (branch `main`).
- [x] Decision: **ChromaDB** is the primary vector store (`configs/config.yaml` → `rag.backend: chromadb`).
- [x] Installed `requirements.txt` into `venv`. Notable resolved majors: pandas 3.0, numpy 2.5, scikit-learn 1.9, sentence-transformers 6.1, chromadb 1.5, fastmcp 4.1, anthropic 1.13, openai 3.29, streamlit 1.65.
- [!] Import check: radon, pandas, numpy, faiss, fastmcp, anthropic, openai, streamlit, pyyaml, dotenv, pytest OK.
  **FAIL**: `sklearn` + `sentence_transformers` (scipy `_isfinite` DLL) and `chromadb` (grpc `cygrpc` DLL) —
  `ImportError: DLL load failed ... An Application Control policy has blocked this file.` Cause: Windows Smart App Control is On.
- [x] Resolution: moved the Python environment to WSL2 Ubuntu (Smart App Control left On).
  - Installed `python3-venv python3-dev build-essential`; created venv `~/.venvs/code-ai`.
  - Installed CPU-only torch (`--index-url https://download.pytorch.org/whl/cpu`) before `requirements.txt` to avoid multi-GB CUDA wheels.
  - Smoke test passed: all 15 packages import; IsolationForest fit/predict, ChromaDB add/count, and
    `all-MiniLM-L6-v2` embedding (dim 384) all work.
  - The Windows `venv/` folder is obsolete (partially broken by Smart App Control) and can be deleted.
- [x] Deleted the obsolete Windows `venv/` (1.8 GB).

### 2026-10-12 - Step 2: Feature Extraction
- [x] `src/config.py` — `load_config()` reads `configs/config.yaml`.
- [x] `src/extract_metrics.py` — CLI `--path <repo>` (optional `--output-dir`, `--config`). Writes to `data/processed/`:
  - `function_metrics.csv` (one row per function/method — the unit for anomaly detection):
    `file, name, classname, is_method, lineno, endline, complexity, loc, sloc, comments, multi, blank, comment_ratio`
  - `file_metrics.csv` (one row per file): `file, loc, lloc, sloc, comments, multi, blank, comment_ratio,
    n_functions, avg_complexity, max_complexity, maintainability_index`
  - `comment_ratio` = (comment lines + multi-line string lines) / loc (radon's "(C + M) % L").
    Single-line docstrings are NOT counted (radon behaviour).
  - Files with syntax errors are skipped and logged; respects `include_extensions` / `exclude_dirs` from config.
- [x] **radon bug worked around**: `Function.endline` stops at the first line of a function's final
  statement (truncates functions ending in multi-line calls/strings). We use `ast` `end_lineno` instead.
  Also do not `textwrap.dedent` function segments (column-0 multi-line strings break tokenizing).
  Before the fix 1,030 / 10,425 sklearn functions had no raw metrics; after: 0.
- [x] `tests/test_extract_metrics.py` — 7 tests (file discovery, CC values, methods, file aggregates,
  syntax-error skip, CLI output, end-line regression). All pass.
- [x] Real-world check: scikit-learn package (671 files, 10,425 functions) in ~40 s. Top CC:
  `check_array` (73), `_lars_path_solver` (70), `from_estimator` (62).

### 2026-11-03 - Step 3: ML Anomaly Detection
- [x] `src/detect_anomalies.py` — CLI `[--input <csv>] [--output-dir] [--config]`, reads `function_metrics.csv`, writes:
  - `function_anomalies.csv`: input columns + `complexity_density`, `anomaly_score` (higher = more unusual),
    `is_anomaly`, `top_driver` / `top_driver_z` (feature with largest |z|), `pc1`, `pc2`, `cluster`; sorted by score.
  - `anomaly_summary.json`: counts, PCA explained variance + loadings, silhouette per k, per-cluster medians/anomaly rate.
  - Pipeline: drop incomplete rows → drop `sloc < min_sloc` → log1p(complexity, sloc) → StandardScaler →
    IsolationForest (contamination 0.05, 200 trees) / PCA(2) / KMeans (k by silhouette over 2–8, sampled at 5k rows).
  - Settings in `configs/config.yaml` → `anomaly_detection` (`DetectionSettings.from_config`).
- [x] **Tuning decision**: first sklearn run ranked 1-line docstring stubs as top anomalies (Isolation Forest flags
  rarity in both directions; `complexity_density` explodes on tiny functions). Fix: `min_sloc: 5` and model features
  `[complexity, sloc, comment_ratio]` (density kept as an output column only). Top results are now real hotspots.
- [x] `tests/test_detect_anomalies.py` — 9 tests. Full suite: 16 pass.
- [x] Real-world check (scikit-learn, 10,425 functions): 2,029 excluded as small, 8,396 scored, 420 anomalies,
  k=3, PCA variance 0.54 / 0.33; ~3 s. Top: `from_estimator`, `check_array`, `_lars_path_solver`,
  `partial_dependence`, `_logistic_regression_path`.

### 2026-11-03 - Step 4: RAG Pipeline
- [x] `src/embeddings.py` — `load_embedder(model_name)` wraps sentence-transformers as `Embedder`
  (list[str] → normalized ndarray). Lazy import; quiets `httpx` request logging.
- [x] `src/build_rag.py` — CLI `--source <repo>` (optional `--store`, `--config`).
  - One chunk per function/method (`ast`), incl. defs inside `if`/`try` blocks; nested functions stay in their parent;
    decorators included in the text. Qualnames like `Shape.Inner.fetch_remote`.
  - **Chunk id = `<file>::<def lineno>`**, the same key as metric/anomaly rows (sklearn: 10,425 ↔ 10,425, exact match).
  - Embedded text = `# <file> :: <qualname>` header + source (MiniLM truncates at 256 tokens, so long functions are
    represented by their signature/docstring/opening lines). Full source stored as the document.
  - ChromaDB `PersistentClient` at `data/vector_store/chroma`, collection `code_chunks`, cosine space; rebuild replaces
    the collection. Collection metadata records `source`, `embedding_model`, `built_at`.
  - FAISS backend not implemented (CLI errors if `rag.backend != chromadb`).
- [x] `src/rag_retrieval.py` — `CodeSearcher` (`from_config`, `search(query, k, file)`, `get(file, lineno)`,
  `find_by_name(qualname, file)`, `count`, `info`). Missing/corrupt store or collection → `VectorStoreUnavailableError`
  with a "run build_rag.py" hint. Warns if the index was built with a different model. Model loads on first search.
  CLI: `python src/rag_retrieval.py "<query>" [-k 5] [--file <path>]`.
- [x] `tests/test_rag.py` — 8 tests, using a hashing fake embedder (no model download). Full suite: 24 pass.
- [x] Real-world check (scikit-learn): index built in ~3 min on CPU, 116 MB. Queries return sensible top hits,
  e.g. "compute the silhouette coefficient" → `silhouette_samples`, `silhouette_score`; first query ~6 s (model load),
  then ~0.02 s. All top-50 anomalies resolve to their chunk via `get(file, lineno)`.

### 2026-11-03 - Decision: ChromaDB only
- [x] FAISS dropped from the plan: removed `rag.backend` config key + check in `build_rag.py`, `faiss-cpu` from
  `requirements.txt`, and FAISS mentions in `CLAUDE.md`. (Package still installed in the venv; harmless.)

### 2026-11-03 - Step 5: FastMCP Server
- [x] `src/analysis_store.py` — `AnalysisStore.load(processed_dir)` over `function_anomalies.csv` +
  `anomaly_summary.json`: `overview`, `file_hotspots`, `top_anomalies`, `get` (adds per-metric percentiles + cluster
  profile), `find` (name or `Class.method`), `status`. JSON-safe output. Missing files → `AnalysisUnavailableError`.
- [x] `src/rag_retrieval.py` — added `CodeSearcher.similar_to(file, lineno, k)` (uses stored embedding, no model load).
- [x] `src/mcp_server.py` — `build_server(ServerContext)`; stdio by default, `--transport http --port`.
  - Tools (all `readOnlyHint`): `get_analysis_overview`, `list_anomalies`, `find_function`, `get_function_details`,
    `search_code`, `find_similar_functions`, `get_refactoring_context` (metrics + percentiles + source + similar
    healthy non-test functions in one call).
  - Prompts: `refactor_function(file, lineno)`, `review_hotspots(limit)`.
  - Lazy data loading: server starts without data; tools return `ToolError` with the command to run.
    Anomaly results auto-reload when the files change.
  - Refactoring examples exclude test files (`is_test_file`): otherwise `check_array`'s "examples" were its own
    tests. With the filter: `_check_sample_weight`, `_check_large_sparse`, `_assert_all_finite`.
- [x] `tests/test_mcp_server.py` — 12 tests running extract → detect → index on a generated repo and calling tools
  through an in-memory `fastmcp.Client`. Full suite: 36 pass.
- [x] End-to-end over real stdio (subprocess) on scikit-learn data: all tools work; `get_refactoring_context` 0.13 s;
  first `search_code` ~9 s (model load), then fast.
- [x] Committed steps 3–5 on branch `feature/ml-rag-mcp` (6c3905a).

### 2026-11-03 - Exclude tests + MCP server connected
- [x] **Decision: test code is excluded from analysis.** `feature_extraction.exclude_tests: true` (config);
  `is_test_file()` moved to `src/extract_metrics.py` and used by `find_source_files` → applies to both metrics and the
  RAG index. `mcp_server.py` imports it for the `exclude_tests` similar-function filter. Full suite: 37 pass.
- [x] Pipeline run on this project itself (current demo data): 9 files, 56 functions, 47 scored, 3 anomalies,
  56 chunks in `data/vector_store/chroma`.
- [x] Registered with Claude Code (local scope, this project only), status ✔ Connected:
  `claude mcp add code-anomaly -- wsl -d Ubuntu -- /home/<you>/.venvs/code-ai/bin/python /mnt/c/<path-to>/anomaly-ai/src/mcp_server.py`
  - Run it from Git Bash with `MSYS_NO_PATHCONV=1`; PowerShell 5.1 strips the `--` separators. Remove with
    `claude mcp remove code-anomaly -s local`.
  - Tools appear in new Claude Code sessions. To analyze another repo, rerun extract → detect → build_rag on it;
    the server picks up new anomaly results automatically, but a rebuilt vector store needs a new session/server restart.

### 2026-11-03 - Direction-aware anomaly flags
- [x] `detect_anomalies.py`: `is_outlier` = raw Isolation Forest verdict; `is_anomaly` now also requires
  `risk_z >= min_risk_z` (1.0), where `risk_z` = largest deviation in the risky direction per
  `risk_directions` (`complexity: high, sloc: high, comment_ratio: low`; unlisted features two-sided).
  `top_driver` = feature with the largest risky deviation. Summary adds `n_outliers`, `risk_directions`, `min_risk_z`.
- [x] sklearn (tests excluded): 3,055 scored, 153 outliers → 125 flagged (complexity 72, sloc 53, comment_ratio 0).
  The 28 dropped were short (median 8 lines), ~74% comments. Top flagged list unchanged.
- [x] Resolved the comment_ratio pending decision. Tests: +2 (commented outlier not flagged, risk directions).

### 2026-11-03 - Step 6: Streamlit Dashboard
- [x] `src/context_builder.py` — shared `function_details`, `similar_functions`, `refactoring_context`, `hit_dict`;
  `mcp_server.py` refactored onto it (behaviour unchanged).
- [x] `src/recommender.py` — `stream_recommendation(context, settings)` streams a Markdown refactoring plan from
  Claude (`client.beta.messages.stream`, `output_config.effort`, server-side refusal fallbacks
  `fallbacks: "default"` + beta `server-side-fallback-2026-07-01`). Friendly `RecommendationError` for missing key,
  rate limits, API/network errors, refusals. Config section `recommender` (model, effort, max_tokens).
- [x] `app.py` — tabs: Overview (KPI tiles, hotspot-files bar chart, flag reasons, K-Means group table),
  Anomaly map (PCA scatter, flagged = orange diamonds, tooltips, zoom, table view), Function explorer (filterable
  table → metrics with percentiles, scrollable source, healthy similar examples, "Ask Claude" with cached result),
  Code search. Sidebar: data source, reload, API key status. `ANOMALY_AI_CONFIG` env var picks another config.
  - Colors: reference palette slots 1–2 (blue/orange), validated all-pairs in light and dark with the dataviz
    validator; bar labels use text tokens per theme (fixed invisible labels in dark mode).
  - Checked visually via headless Edge screenshots of every tab in both themes (on sklearn data).
- [x] Tests: `tests/test_recommender.py` (6, fake client) + `tests/test_app.py` (2, Streamlit AppTest). Suite: 47 pass.
- How to run (WSL): `streamlit run app.py`, open http://localhost:8501. For the sklearn demo data:
  `ANOMALY_AI_CONFIG=<path>/config.yaml streamlit run app.py`.

### 2026-11-03 - Easy to run + README
- [x] Committed dashboard work on `feature/ml-rag-mcp` (5999e6a).
- [x] `src/pipeline.py` — `--path <repo>` runs extract → detect → build_rag, stops at the first failing step;
  `--skip-index` skips the slow index step. 4 tests (`tests/test_pipeline.py`). Suite: 51 pass.
- [x] `analyze.bat` (drag a folder on it, or paste a path) and `dashboard.bat` (starts Streamlit in WSL and opens
  the browser). They convert paths with `wslpath`; venv/distro are `set` at the top. `.gitattributes` keeps `*.bat`
  CRLF. Env vars `NO_DASHBOARD_PROMPT` / `NO_BROWSER` exist for unattended testing.
  Verified: `analyze.bat` on this project (3 steps, ~15 s); `dashboard.bat` serves on :8501.
- [x] `README.md` — overview, how it works, quick start, setup, commands, MCP, config, layout.
- [x] `CLAUDE.md` Common Commands: added the one-command pipeline.
- [x] API key set up in `.env` (git-ignored) and verified: one real recommendation (33 s, good quality) and a
  free `models.list` auth check.
- [x] Plain-language "In plain words" explanations added for the user (module docstrings + step comments) in
  `extract_metrics`, `detect_anomalies` (Steps 1-6), `build_rag`, `rag_retrieval`, `context_builder`,
  `recommender`, `mcp_server`, `pipeline`, `app.py`. Keep this style when editing these files.

### 2026-11-03 - Hebrew comments
- [x] Added short one-line Hebrew comments next to the existing English ones (English kept), across all of
  `src/`, `app.py` and `tests/` (~213 lines, comments only): a `# בעברית: ...` summary at the top of each file,
  one line above every function/class/tool/test, and above key steps (e.g. `detect_anomalies` Steps 1-6).
  User wants both languages; keep adding a short Hebrew line for new functions. Suite: 51 pass.

### 2026-11-07 - Claude sees whole functions (configurable context limits)
- [x] Problem: Claude got only the first 300 lines of a function (and 60 per example), hard-coded. The long
  functions are the main refactoring targets, so they were exactly the ones cut off.
- [x] New config section `refactoring_context` (`source_max_lines: 1000`, `n_examples: 3`,
  `example_max_lines: 60`) read by `ContextSettings.from_config` in `src/context_builder.py`. Used by both the
  dashboard (`app.py` function panel) and the MCP server (`get_refactoring_context` defaults via
  `ServerContext.context_settings`), so both send the same amount of code.
  - 1000 is a safety net against accidentally huge requests (e.g. generated code), not a budget: real
    functions arrive whole. Truncation is still flagged (`source_truncated`) and Claude is told to say what it
    could not see (system prompt + tool description).
- [x] Tests: +2 (`test_context_settings_from_config`, `test_refactoring_context_uses_configured_limits`), and the
  bundle test checks the default sends the whole function. Suite: 53 pass.

### 2026-12-28 - Prepared for publishing
- [x] README rewritten: scikit-learn results and screenshots (`docs/images/`), design decisions, limitations,
  cross-platform quick start. Numbers come from a fresh full pipeline run (3,055 scored, 153 outliers, 125 flagged).
- [x] Launchers use `~/.venvs/code-ai` instead of a hard-coded home directory.
- [x] Removed the unused `openai` dependency; `anthropic` minimum raised to the tested version (1.13).
- [x] Personal notes and machine-specific files are no longer tracked.

### Project Initialization
- [x] Defined `CLAUDE.md` architecture and guidelines.

---

## Active Work-in-Progress
- (none)

## Pending Decisions
- sklearn's shipped test helpers (`utils/estimator_checks.py`, `utils/_testing.py`) are not caught by
  `is_test_file` and top the hotspot list. Widen the rule (e.g. `*_testing.py`, `*checks.py`) or leave as-is?

## Roadmap / Next Steps
- [x] Step 2: Feature extraction (`src/extract_metrics.py`)
- [x] Step 3: ML Anomaly Detection (`src/detect_anomalies.py`) — Isolation Forest, PCA, K-Means on `function_metrics.csv`
- [x] Step 4: RAG Pipeline (`src/build_rag.py`, `src/rag_retrieval.py`) — ChromaDB + MiniLM embeddings
- [x] Step 5: FastMCP Server Tools (`src/mcp_server.py`, `src/analysis_store.py`)
- [x] Step 6: Streamlit Dashboard UI (`app.py`, `src/recommender.py`, `src/context_builder.py`)
- [x] AI recommendations verified with a real API key; scikit-learn is the demo repository
