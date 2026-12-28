"""Assemble per-function context from anomaly results + the code index.

In plain words: for one function, gather everything useful in one place: its
numbers (and how they rank against all other functions), its code, and similar
functions that were NOT flagged, as examples of healthier structure. This is the
briefing used by the dashboard, the MCP tools and the Claude recommendation.

Shared by the MCP server (tools) and the dashboard / recommender, so both see
exactly the same view of a function.
"""

# בעברית: אוסף את כל המידע על פונקציה אחת ל"תיק" אחד.
from dataclasses import dataclass
from typing import Any

from src.analysis_store import AnalysisStore
from src.extract_metrics import is_test_file
from src.rag_retrieval import CodeSearcher, SearchHit


# שגיאה: אין פונקציה כזו בתוצאות
class FunctionNotFoundError(LookupError):
    """No scored function at the requested (file, lineno)."""


# כמה מהקוד נכנס ל"תיק" שנשלח ל-Claude (מגיע מ-config.yaml)
@dataclass
class ContextSettings:
    """Size limits for the refactoring context (mirrors the ``refactoring_context`` config section).

    In plain words: how much code Claude gets to read. The limits are a safety net
    against accidentally huge (and costly) requests, not a way to save on normal ones:
    ``source_max_lines`` is set high enough that real functions arrive whole.
    """

    source_max_lines: int = 1000
    n_examples: int = 3
    example_max_lines: int = 60

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ContextSettings":
        """Build settings from the full project config, falling back to defaults."""
        section = config.get("refactoring_context", {})
        return cls(
            source_max_lines=section.get("source_max_lines", 1000),
            n_examples=section.get("n_examples", 3),
            example_max_lines=section.get("example_max_lines", 60),
        )


# מקצר קוד ארוך למספר שורות מקסימלי
def truncate_source(source: str, max_lines: int) -> dict[str, Any]:
    """Source cut to ``max_lines`` plus truncation info."""
    lines = source.splitlines()
    return {
        "source": "\n".join(lines[:max_lines]),
        "source_truncated": len(lines) > max_lines,
        "source_total_lines": len(lines),
    }


# תוצאת חיפוש כמילון + האם היא חריגה
def hit_dict(
    hit: SearchHit, analysis: AnalysisStore | None, max_lines: int | None = None
) -> dict[str, Any]:
    """Search hit as a dict, annotated with its anomaly status when available."""
    out: dict[str, Any] = {
        "file": hit.file, "lineno": hit.lineno, "endline": hit.endline,
        "qualname": hit.qualname, "similarity": hit.score,
        "anomaly": analysis.status(hit.file, hit.lineno) if analysis else None,
    }
    if max_lines:
        out.update(truncate_source(hit.source, max_lines))
    return out


# מדדים + אחוזונים + קוד של פונקציה אחת
def function_details(
    analysis: AnalysisStore,
    searcher: CodeSearcher | None,
    file: str,
    lineno: int,
    max_source_lines: int | None = 200,
) -> dict[str, Any]:
    """Metrics, percentiles, cluster profile and (if a searcher and a limit are given) source.

    Raises:
        FunctionNotFoundError: If the function was not scored.
    """
    details = analysis.get(file, lineno)
    if details is None:
        raise FunctionNotFoundError(
            f"No scored function at {file}:{lineno}. Use find_function or list_anomalies "
            "to get a valid (file, lineno)."
        )
    if searcher is not None and max_source_lines:
        hit = searcher.get(file, lineno)
        details.update(truncate_source(hit.source, max_source_lines) if hit else {"source": None})
    return details


# פונקציות דומות (אפשר רק "בריאות" ובלי בדיקות)
def similar_functions(
    analysis: AnalysisStore | None,
    searcher: CodeSearcher,
    file: str,
    lineno: int,
    k: int = 5,
    only_non_anomalous: bool = False,
    exclude_tests: bool = False,
    max_source_lines: int | None = None,
) -> list[dict[str, Any]]:
    """Functions most similar to ``file:lineno``, optionally only healthy / non-test ones."""
    filtering = only_non_anomalous or exclude_tests
    # מביאים יותר תוצאות מהנדרש, כי חלק יסוננו
    pool = searcher.similar_to(file, lineno, min(k * 10, 100) if filtering else k)
    if exclude_tests:
        pool = [h for h in pool if not is_test_file(h.file)]
    results = [hit_dict(h, analysis, max_source_lines) for h in pool]
    if only_non_anomalous:
        results = [r for r in results if r["anomaly"] and not r["anomaly"]["is_anomaly"]]
    return results[:k]


# ה"תיק" המלא שנשלח ל-Claude ולדשבורד
def refactoring_context(
    analysis: AnalysisStore,
    searcher: CodeSearcher,
    file: str,
    lineno: int,
    n_examples: int = 3,
    max_source_lines: int = 1000,
    example_max_lines: int = 60,
) -> dict[str, Any]:
    """Details + source + similar healthy non-test functions (short excerpts).

    Raises:
        FunctionNotFoundError: If the function was not scored.
    """
    context = function_details(analysis, searcher, file, lineno, max_source_lines)
    context["healthy_similar_functions"] = (
        similar_functions(analysis, searcher, file, lineno, n_examples, only_non_anomalous=True,
                          exclude_tests=True, max_source_lines=example_max_lines)
        if n_examples else []
    )
    return context
