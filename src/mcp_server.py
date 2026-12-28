"""FastMCP server exposing anomaly results and code search to AI agents.

In plain words: MCP (Model Context Protocol) is a standard way to give an AI
assistant "tools" it can call. This file is like a phone line into the project:
each function marked @mcp.tool is a number Claude can call (e.g. "list the worst
functions", "show me this function's code"). Claude reads each tool's description
to decide which one to use, so those descriptions are written for the AI.
The tools only read data; they can't change your code.

Tools are thin wrappers over :mod:`src.analysis_store` (ML results) and
:mod:`src.rag_retrieval` (vector search). Data is loaded lazily, so the server
starts even before the pipeline has run; tools then return an error telling the
agent which command builds the missing data. Anomaly results are reloaded
automatically when the files on disk change.

Usage:
    python src/mcp_server.py                      # stdio (Claude Code / Desktop)
    python src/mcp_server.py --transport http --port 8000
"""

# בעברית: "קו טלפון" שדרכו Claude שואל על תוצאות הניתוח.
import argparse
import logging
import sys
from pathlib import Path
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis_store import AnalysisStore, AnalysisUnavailableError
from src.build_rag import CHROMA_SUBDIR, DEFAULT_COLLECTION
from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder
from src.context_builder import (
    ContextSettings,
    FunctionNotFoundError,
    function_details,
    hit_dict,
    refactoring_context,
    similar_functions,
)
from src.rag_retrieval import CodeSearcher, VectorStoreUnavailableError

logger = logging.getLogger(__name__)

# הסבר כללי ל-Claude: מה יש כאן ובאיזה סדר להשתמש בכלים
SERVER_INSTRUCTIONS: str = """\
Code anomaly analysis for one Python repository. Functions were measured
(cyclomatic complexity, source lines, comment ratio) and scored with an
Isolation Forest; higher anomaly_score = more unusual. Functions are identified
by (file, lineno): file is repository-relative, lineno is the `def` line.

Suggested workflow:
1. get_analysis_overview: scale of the problem, clusters, hotspot files.
2. list_anomalies: pick targets (filter by file or top_driver).
3. get_refactoring_context: metrics, percentiles, source and similar healthy
   functions for one target, all in one call. Base recommendations on it.
Use search_code / find_function to locate code by meaning or by name, and
find_similar_functions to compare a function with its look-alikes.
"""
# מסמן שהכלים רק קוראים ולא משנים כלום
READ_ONLY: dict[str, bool] = {"readOnlyHint": True, "idempotentHint": True}

# תיאור משותף לפרמטרים "קובץ" ו"שורה"
FileArg = Annotated[str, Field(description="Repository-relative path, e.g. 'utils/validation.py'.")]
LinenoArg = Annotated[int, Field(description="Line number of the function's `def` statement.", ge=1)]


# טוען נתונים רק כשצריך, ומשתף אותם בין כל הכלים
class ServerContext:
    """Lazily loaded data sources shared by all tools."""

    def __init__(
        self,
        processed_dir: Path,
        store_path: Path,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str | None = None,
        embedder: Embedder | None = None,
        context_settings: ContextSettings | None = None,
    ) -> None:
        self.processed_dir = processed_dir
        self.store_path = store_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedder = embedder
        self.context_settings = context_settings or ContextSettings()
        self._analysis: AnalysisStore | None = None
        self._analysis_mtime: float = -1.0
        self._searcher: CodeSearcher | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ServerContext":
        rag = config.get("rag", {})
        return cls(
            processed_dir=PROJECT_ROOT / config["paths"]["processed_data"],
            store_path=PROJECT_ROOT / config["paths"]["vector_store"] / CHROMA_SUBDIR,
            collection_name=rag.get("collection", DEFAULT_COLLECTION),
            embedding_model=rag.get("embedding_model"),
            context_settings=ContextSettings.from_config(config),
        )

    # תוצאות ה-ML (נטענות מחדש אם הקבצים השתנו)
    def analysis(self) -> AnalysisStore:
        """Anomaly results, reloaded when the files change. Raises ToolError if missing."""
        mtime = AnalysisStore.results_mtime(self.processed_dir)
        if self._analysis is None or mtime != self._analysis_mtime:
            try:
                self._analysis = AnalysisStore.load(self.processed_dir)
            except AnalysisUnavailableError as e:
                raise ToolError(str(e)) from e
            self._analysis_mtime = mtime
        return self._analysis

    # כמו analysis, אבל מחזיר None במקום שגיאה
    def analysis_or_none(self) -> AnalysisStore | None:
        try:
            return self.analysis()
        except ToolError:
            return None

    # אינדקס החיפוש (נטען רק בפעם הראשונה)
    def searcher(self) -> CodeSearcher:
        """Vector store searcher. Raises ToolError if the index is missing or broken."""
        if self._searcher is None:
            try:
                self._searcher = CodeSearcher(
                    self.store_path, self.collection_name, self.embedding_model, self.embedder
                )
            except VectorStoreUnavailableError as e:
                raise ToolError(str(e)) from e
        return self._searcher


# יוצר את השרת ומגדיר את כל הכלים
def build_server(ctx: ServerContext) -> FastMCP:
    """Create the FastMCP app with all tools and prompts bound to ``ctx``."""
    mcp = FastMCP("code-anomaly-analysis", instructions=SERVER_INSTRUCTIONS)
    limits = ctx.context_settings  # tool defaults below come from config.yaml

    # כלי: תמונה כללית של הניתוח
    @mcp.tool(annotations=READ_ONLY)
    def get_analysis_overview(
        top_files: Annotated[int, Field(description="How many hotspot files to list.", ge=1, le=50)] = 10,
    ) -> dict[str, Any]:
        """Summarize the whole analysis: how many functions were scored and flagged,
        which metric drives the anomalies, K-Means cluster profiles (median metrics,
        anomaly rate) and the files with the most anomalous functions.
        Call this first to understand the codebase before drilling in."""
        return ctx.analysis().overview(top_files)

    # כלי: רשימת הפונקציות החריגות
    @mcp.tool(annotations=READ_ONLY)
    def list_anomalies(
        limit: Annotated[int, Field(description="Maximum results.", ge=1, le=100)] = 10,
        file: Annotated[str | None, Field(description="Only functions in this file.")] = None,
        top_driver: Annotated[str | None, Field(
            description="Only anomalies driven mainly by this metric: "
                        "'complexity', 'sloc' or 'comment_ratio'.")] = None,
    ) -> list[dict[str, Any]]:
        """List functions flagged as anomalous, most anomalous first. Only functions that
        are unusual in a risky way (more complex, longer, or less commented than typical)
        are flagged. Each result has file, lineno, qualname, metrics (complexity, sloc,
        comment_ratio), anomaly_score, top_driver (the metric that is worst relative to
        typical), top_driver_z (its z-score) and risk_z (how far it is in the bad direction)."""
        return ctx.analysis().top_anomalies(limit, file, top_driver)

    # כלי: חיפוש פונקציה לפי שם
    @mcp.tool(annotations=READ_ONLY)
    def find_function(
        name: Annotated[str, Field(description="Function name ('fit') or Class.method ('Ridge.fit').")],
        file: Annotated[str | None, Field(description="Only look in this file.")] = None,
    ) -> list[dict[str, Any]]:
        """Locate functions by exact name and return their metrics and anomaly status.
        Use this to get the (file, lineno) key needed by the other tools.
        Functions shorter than the analysis' min_sloc are not scored and won't appear."""
        return ctx.analysis().find(name, file)

    # כלי: כל הפרטים על פונקציה אחת
    @mcp.tool(annotations=READ_ONLY)
    def get_function_details(
        file: FileArg,
        lineno: LinenoArg,
        include_source: Annotated[bool, Field(description="Include the function's source code.")] = True,
        max_source_lines: Annotated[int, Field(description="Truncate source after this many lines.", ge=1)] = 200,
    ) -> dict[str, Any]:
        """Get one function's metrics, anomaly score, percentile rank of each metric
        among all scored functions (e.g. complexity 99.5 = more complex than 99.5% of
        functions), its cluster's typical profile, and optionally its source."""
        analysis = ctx.analysis()
        try:
            if not include_source:
                return function_details(analysis, None, file, lineno, None)
            return function_details(analysis, ctx.searcher(), file, lineno, max_source_lines)
        except FunctionNotFoundError as e:
            raise ToolError(str(e)) from e

    # כלי: חיפוש קוד לפי משמעות
    @mcp.tool(annotations=READ_ONLY)
    def search_code(
        query: Annotated[str, Field(description="What the code does, in plain words or as a code snippet.")],
        k: Annotated[int, Field(description="Number of results.", ge=1, le=25)] = 5,
        file: Annotated[str | None, Field(description="Only search this file.")] = None,
        include_source: Annotated[bool, Field(description="Include each result's source.")] = False,
    ) -> list[dict[str, Any]]:
        """Semantic search over all functions in the repository. Returns the closest
        matches by meaning with a similarity score (0-1) and their anomaly status.
        Use it to find where a behaviour is implemented or to find existing helpers
        a refactoring could reuse."""
        hits = ctx.searcher().search(query, k=k, file=file)
        analysis = ctx.analysis_or_none()
        return [hit_dict(h, analysis, 80 if include_source else None) for h in hits]

    # כלי: פונקציות דומות
    @mcp.tool(annotations=READ_ONLY)
    def find_similar_functions(
        file: FileArg,
        lineno: LinenoArg,
        k: Annotated[int, Field(description="Number of results.", ge=1, le=25)] = 5,
        only_non_anomalous: Annotated[bool, Field(
            description="Return only functions that were scored and NOT flagged, "
                        "i.e. healthy examples of similar code.")] = False,
        exclude_tests: Annotated[bool, Field(
            description="Skip functions in test files (tests/ dirs, test_*.py, *_test.py).")] = False,
    ) -> list[dict[str, Any]]:
        """Find functions whose code is most similar to the given function. Useful for
        spotting duplicated logic or finding well-structured look-alikes to model a
        refactoring on."""
        return similar_functions(
            ctx.analysis_or_none(), ctx.searcher(), file, lineno, k, only_non_anomalous, exclude_tests
        )

    # כלי: כל מה שצריך כדי להמליץ על שיפור
    @mcp.tool(annotations=READ_ONLY)
    def get_refactoring_context(
        file: FileArg,
        lineno: LinenoArg,
        n_examples: Annotated[int, Field(description="Similar healthy functions to include.", ge=0, le=10)] = limits.n_examples,
        max_source_lines: Annotated[int, Field(description="Truncate the target's source after this many lines.", ge=1)] = limits.source_max_lines,
    ) -> dict[str, Any]:
        """Everything needed to recommend a refactoring for one function, in one call:
        its metrics, anomaly score, percentile ranks and cluster profile; its source;
        and similar non-test functions that were NOT flagged (with short source excerpts)
        as in-repo examples of healthier structure. Use this before writing recommendations.
        If source_truncated is true, say which part you could not see."""
        try:
            return refactoring_context(
                ctx.analysis(), ctx.searcher(), file, lineno, n_examples, max_source_lines,
                limits.example_max_lines,
            )
        except FunctionNotFoundError as e:
            raise ToolError(str(e)) from e

    # תבנית שאלה מוכנה: המלצה לפונקציה אחת
    @mcp.prompt
    def refactor_function(file: str, lineno: int) -> str:
        """Ask for a refactoring plan for one function."""
        return (
            f"Review the function at {file}:{lineno}.\n"
            "1. Call get_refactoring_context for it.\n"
            "2. Explain in two or three sentences why it was flagged, citing its metrics "
            "and percentiles.\n"
            "3. Propose concrete refactorings (e.g. extract helpers, split responsibilities, "
            "replace branching with a lookup/dispatch), naming the new functions and what "
            "moves into each. Reuse patterns from the healthy similar functions where they fit; "
            "use search_code to look for existing helpers before inventing new ones.\n"
            "4. Estimate the resulting complexity of each piece and list risks (behaviour "
            "changes, callers to update, tests to add)."
        )

    # תבנית שאלה מוכנה: סקירה של הפונקציות הגרועות
    @mcp.prompt
    def review_hotspots(limit: int = 5) -> str:
        """Ask for a prioritized refactoring review of the worst functions."""
        return (
            "Produce a prioritized refactoring review of this codebase.\n"
            "1. Call get_analysis_overview and summarize the overall picture.\n"
            f"2. Call list_anomalies with limit={limit}. For each function, call "
            "get_refactoring_context.\n"
            "3. For each, give: why it is flagged, the recommended refactoring, expected "
            "benefit, and effort (S/M/L).\n"
            "4. Finish with a ranked action list, highest benefit-to-effort first."
        )

    return mcp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run the code anomaly MCP server.")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (http transport only).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (http transport only).")
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path.")
    return parser.parse_args(argv)


# נקודת הכניסה: מפעיל את השרת
def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Logs go to stderr; stdout carries the stdio protocol."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr)
    args = parse_args(argv)
    mcp = build_server(ServerContext.from_config(load_config(args.config)))
    if args.transport == "http":
        mcp.run(transport="http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio", show_banner=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
