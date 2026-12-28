# Code Anomaly Analysis

Finds the functions in a Python codebase that most need refactoring, explains why, and
suggests how to fix them.

It measures every function, uses unsupervised machine learning to spot the ones that are
unusually large, branchy or under-documented compared with the rest of *that* codebase, and
builds a searchable index of the code. You explore the results in a dashboard, or let an AI
assistant (Claude) query them through an MCP server and write refactoring plans grounded in
the real code.

![Anomaly map: every scikit-learn function, with flagged ones in orange](docs/images/anomaly-map.png)

## Example: scikit-learn

Running the full pipeline on the installed `sklearn` package, with test code excluded:

| | |
|---|---|
| Functions indexed for search | 4,169 |
| Functions scored (5+ source lines) | 3,055 |
| Statistical outliers (Isolation Forest) | 153 |
| **Flagged** (outliers in a bad direction) | **125, in 78 files** |

The highest-ranked functions:

| Function | File | Complexity | Source lines |
|---|---|---:|---:|
| `LogisticRegressionCV.fit` | `linear_model/_logistic.py` | 51 | 329 |
| `BaseHistGradientBoosting.fit` | `ensemble/_hist_gradient_boosting/gradient_boosting.py` | 53 | 379 |
| `NeighborsBase._fit` | `neighbors/_base.py` | 52 | 195 |
| `_lars_path_solver` | `linear_model/_least_angle.py` | 70 | 274 |
| `_ridge_regression` | `linear_model/_ridge.py` | 42 | 183 |

### Example recommendation

From Claude's review of `_ridge_regression`:

> Cyclomatic complexity is **42** and SLOC is **183**. Both sit at the **99.6th percentile** of
> the repository, and both are roughly 4–5× the cluster medians (9 and 40). [...]
>
> **`_solve_sag(...)`**: Move the `max_squared_sum` precompute, the three preallocations, the
> per-target loop, and the scalar-unwrapping of `intercept`. This follows `_solve_sparse_cg`:
> preallocate a `coefs` array and fill it column by column inside a dedicated `_solve_*` function.

The [full, unedited output](docs/example-recommendation.md) covers seven extractions, expected
complexity, risks and tests.

<details>
<summary>More screenshots</summary>

**Overview**
![Overview tab with headline numbers and hotspot files](docs/images/overview.png)

**Function explorer**
![Function explorer tab with the ranked list of flagged functions](docs/images/function-explorer.png)

**Code search**
![Code search tab with results for "compute the silhouette coefficient"](docs/images/code-search.png)

</details>

## How it works

```
 your repo ──► 1. measure ──► 2. detect anomalies ──► 3. index code ──┬──► dashboard (Streamlit)
               (radon)        (Isolation Forest,      (MiniLM          │    + "Ask Claude" advice
                               PCA, K-Means)           embeddings,     │
                                                       ChromaDB)       └──► MCP server ──► Claude
```

1. **Measure** (`src/extract_metrics.py`): cyclomatic complexity, lines of code and comment
   ratio for every function and file.
2. **Detect anomalies** (`src/detect_anomalies.py`):
   - An Isolation Forest scores how unusual each function is.
   - A function is **flagged** only if it is unusual *in a bad direction*: more complex,
     longer, or less commented than typical. Small, well-documented functions are rare too,
     but they are never flagged.
   - PCA places functions on a 2-D map, and K-Means groups similar ones.
   - Tiny functions (under 5 lines) and test code are skipped.
3. **Index code** (`src/build_rag.py`): one chunk per function is embedded and stored in
   ChromaDB, so code can be searched by meaning ("validate input array") and similar
   functions can be found.
4. **Explore** (`app.py`): the dashboard has four tabs:
   - **Overview:** headline numbers, hotspot files and function groups.
   - **Anomaly map:** every function on the PCA map, with flagged ones highlighted.
   - **Function explorer:** metrics with percentiles, source, healthier similar functions
     from the same repo, and an **Ask Claude** button that streams a refactoring plan.
   - **Code search:** find functions by describing what they do.
5. **Agents** (`src/mcp_server.py`): seven read-only MCP tools (overview, list anomalies,
   find function, details, semantic search, similar functions, refactoring context), plus
   two review prompts.

## Design decisions

- **"Normal" is learned from each codebase.** There are no labelled examples or fixed
  thresholds such as "complexity over 10 is bad". Functions are compared with their neighbours.
- **Unusual is not the same as bad.** An Isolation Forest flags rarity in every direction. On
  scikit-learn, 28 of the 153 outliers were only unusually short or well documented, so a
  second, direction-aware check drops them.
- **One key links everything.** A function is identified by its file and `def` line in the
  metrics, the anomaly results and the vector index, so results join without name matching.
- **Advice is grounded in the repo.** Claude receives the function's metrics, its source, and
  similar functions from the same codebase that were *not* flagged, as examples to follow.
- **Dashboard and agents share one code path** (`src/context_builder.py`), so both see the
  same view of a function.

## Setup

Developed and tested on Python 3.14 (Linux).

```bash
git clone https://github.com/daveshoi7-a11y/anomaly-ai.git
cd anomaly-ai
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only, much smaller
pip install -r requirements.txt
```

## Quick start

```bash
python src/pipeline.py --path /path/to/a/python/repo
streamlit run app.py          # opens http://localhost:8501
```

The first run downloads the embedding model. The dashboard always shows the most recently
analyzed project.

### AI recommendations (optional)

Everything except the **Ask Claude** button works without an API key. To enable it, copy
`.env.example` to `.env` (git-ignored) and add a key from https://console.anthropic.com,
which is billed per use:

```
ANTHROPIC_API_KEY=sk-ant-...
```

The model and effort level are set under `recommender` in `configs/config.yaml`.

### Windows launchers

On Windows the project runs in WSL Ubuntu, because Smart App Control can block some of the
compiled ML libraries. The launchers expect a virtual environment at `~/.venvs/code-ai` inside
WSL; to use another location or distribution, edit the `set "..."` lines at the top of each file.

- **`analyze.bat`**: drag a project folder onto it, or double-click it and paste a path.
- **`dashboard.bat`**: opens the dashboard. Close the black window to stop it.

## Commands

| What | Command |
|---|---|
| Whole analysis in one go | `python src/pipeline.py --path <repo>` (`--skip-index` to skip the slow step) |
| 1. Measure only | `python src/extract_metrics.py --path <repo>` |
| 2. Detect anomalies only | `python src/detect_anomalies.py` |
| 3. Build code index only | `python src/build_rag.py --source <repo>` |
| Search code from the terminal | `python src/rag_retrieval.py "what the code does" -k 5` |
| Dashboard | `streamlit run app.py` |
| MCP server | `python src/mcp_server.py` (stdio) or `--transport http --port 8000` |
| Tests | `pytest` |

All outputs go to `data/` (git-ignored). Set `ANOMALY_AI_CONFIG=<path>` to point the
dashboard at a different config file.

## Using it from Claude Code (MCP)

Register the server once, using absolute paths:

```bash
claude mcp add code-anomaly -- /path/to/.venv/bin/python /path/to/anomaly-ai/src/mcp_server.py
```

On Windows with WSL, run this from Git Bash (`MSYS_NO_PATHCONV=1` stops path rewriting):

```bash
MSYS_NO_PATHCONV=1 claude mcp add code-anomaly -- wsl -d Ubuntu -- \
  /home/<you>/.venvs/code-ai/bin/python /mnt/c/<path-to>/anomaly-ai/src/mcp_server.py
```

Then, in a new Claude Code session in this folder, ask for example: *"Use the code-anomaly
tools to review the worst functions and suggest refactorings."* The server reads the same
`data/` as the dashboard and reloads anomaly results automatically after a new analysis.
Restart the session after rebuilding the code index.

## Configuration

`configs/config.yaml`:

| Section | Key settings |
|---|---|
| `feature_extraction` | `include_extensions`, `exclude_dirs`, `exclude_tests` |
| `anomaly_detection` | `features`, `min_sloc`, `risk_directions`, `min_risk_z`, `contamination`, `kmeans_k_range` |
| `rag` | `embedding_model`, `collection`, `batch_size` |
| `refactoring_context` | `source_max_lines`, `n_examples`, `example_max_lines` |
| `recommender` | `model`, `effort`, `max_tokens` |

## Limitations

- Python only, and only three metrics: complexity, length and comment ratio. It does not
  measure coupling, duplication or test coverage.
- Single-line docstrings do not count as comments (radon's behaviour), so the comment ratio
  understates some documented functions.
- A flag means "look here first", not "this is wrong". There is no labelled ground truth, so
  accuracy has not been measured.
- About 5% of functions are treated as outliers by design (`contamination`), so even a clean
  codebase will have some.
- The embedding model reads only the first 256 tokens, so search represents a long function
  by its signature, docstring and opening lines.

## Project layout

```
app.py                  Streamlit dashboard
analyze.bat             Double-click: analyze a folder
dashboard.bat           Double-click: open the dashboard
configs/config.yaml     All settings
src/
  extract_metrics.py    Step 1: radon metrics
  detect_anomalies.py   Step 2: Isolation Forest / PCA / K-Means
  build_rag.py          Step 3: chunk + embed + ChromaDB
  pipeline.py           Steps 1-3 in one command
  rag_retrieval.py      Code search over the index
  analysis_store.py     Read access to anomaly results
  context_builder.py    Per-function context (shared by dashboard and MCP)
  recommender.py        Claude refactoring recommendations
  mcp_server.py         FastMCP server
  embeddings.py, config.py
docs/                   Screenshots and an example recommendation
tests/                  pytest suite
PROGRESS.md             Development log
```
