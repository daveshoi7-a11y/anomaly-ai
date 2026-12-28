# Progress Log

**Status:** all six steps are built and working (metrics → ML → code index → MCP server →
dashboard → AI recommendations). 53 tests pass.

## Milestones

| Date | Milestone |
|---|---|
| 2026-10-12 | Project scaffolding; metric extraction with radon |
| 2026-11-03 | Anomaly detection (Isolation Forest, PCA, K-Means) |
| 2026-11-03 | Code index and semantic search (MiniLM embeddings, ChromaDB) |
| 2026-11-03 | FastMCP server: seven read-only tools and two prompts |
| 2026-11-03 | Streamlit dashboard, AI recommendations, one-command pipeline |
| 2026-11-07 | Configurable context limits, so long functions reach Claude whole |
| 2026-12-28 | Documentation, screenshots and cleanup for publishing |

## Problems solved

- **radon cut functions short.** Its `endline` stops at the first line of a function's last
  statement, so 1,030 of 10,425 scikit-learn functions (tests included) had no line metrics.
  Taking the end line from Python's `ast` module fixed all of them.
- **Trivial functions topped the ranking.** One-line stubs looked anomalous because complexity
  per line explodes at that size. Functions under 5 source lines are now skipped, and that
  feature is no longer a model input.
- **Harmless functions were flagged.** Isolation Forest flags rarity in both directions. A
  direction-aware check cut scikit-learn's flags from 153 to 125; the 28 dropped were short
  and mostly comments.
- **Tests were suggested as refactoring examples.** For `check_array`, the most similar
  functions were its own tests. Test code is now excluded from the analysis.

## Decisions

- **ChromaDB as the only vector store.** It keeps vectors, source and metadata together on disk.
- **WSL on Windows.** Smart App Control blocks some compiled ML libraries.

## Open items

- scikit-learn's shipped test helpers (`utils/estimator_checks.py`, `utils/_testing.py`) are not
  recognised as test code and top the hotspot list.
- Measure flag quality against a labelled signal, such as functions later changed by bug fixes.
