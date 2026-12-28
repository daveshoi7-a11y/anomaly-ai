"""Tests for src/analysis_store.py and src/mcp_server.py (full pipeline on a tiny repo)."""

# בעברית: בדיקות לשרת ה-MCP ולקריאת התוצאות.
import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from src.analysis_store import AnalysisStore, AnalysisUnavailableError
from src.build_rag import build_index, chunk_repository
from src.context_builder import ContextSettings
from src.detect_anomalies import DEFAULT_FEATURES, DEFAULT_LOG_FEATURES, DetectionSettings, detect_anomalies
from src.extract_metrics import extract_metrics
from src.mcp_server import ServerContext, build_server
from tests.test_rag import fake_embedder


# מייצר קוד של פונקציה פשוטה לדוגמה
def simple_function(i: int) -> str:
    return (
        f"def helper_{i}(values):\n"
        f'    """Return values scaled by {i}."""\n'
        f"    result = []\n"
        f"    for v in values:\n"
        f"        result.append(v * {i})\n"
        f"    total = sum(result)\n"
        f"    return result, total\n"
    )


# מייצר קוד של פונקציה ענקית ומסובכת לדוגמה
def monster_function(n_branches: int = 30, name: str = "process_everything") -> str:
    branches = "".join(
        f"    if mode == {i}:\n        out = data + {i}\n    elif mode < {i} and data:\n        out = data - {i}\n"
        for i in range(n_branches)
    )
    return f"def {name}(mode, data):\n    out = None\n{branches}    return out\n"


# מריץ את כל התהליך פעם אחת על פרויקט קטן
@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> ServerContext:
    """Run extract -> detect -> index on a generated repo; return a server context."""
    base = tmp_path_factory.mktemp("pipeline")
    repo = base / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "helpers.py").write_text("\n\n".join(simple_function(i) for i in range(40)))
    (repo / "pkg" / "engine.py").write_text(monster_function())
    (repo / "tests").mkdir()
    (repo / "tests" / "test_helpers.py").write_text(monster_function(2, "test_process_modes"))

    metrics = extract_metrics(repo, [".py"], [])
    settings = DetectionSettings(
        features=DEFAULT_FEATURES, log_features=DEFAULT_LOG_FEATURES, contamination=0.05
    )
    result = detect_anomalies(metrics.functions, settings)
    processed = base / "processed"
    processed.mkdir()
    result.functions.to_csv(processed / "function_anomalies.csv", index=False)
    (processed / "anomaly_summary.json").write_text(json.dumps(result.summary))

    chunks, _ = chunk_repository(repo, [".py"], [])
    store = base / "store"
    build_index(chunks, fake_embedder, store, collection_metadata={"embedding_model": "fake"})
    return ServerContext(processed, store, embedder=fake_embedder)


# קורא לכלי MCP ומחזיר את התשובה
def call(ctx: ServerContext, tool: str, args: dict[str, Any] | None = None) -> Any:
    """Call a tool through an in-memory MCP client and return its structured result."""
    async def run() -> Any:
        async with Client(build_server(ctx)) as client:
            result = await client.call_tool(tool, args or {}, raise_on_error=False)
            if result.is_error:
                raise RuntimeError(result.content[0].text)
            return result.structured_content.get("result", result.structured_content)
    return asyncio.run(run())


# --- AnalysisStore ----------------------------------------------------------

# בלי קבצי תוצאות: שגיאה ברורה
def test_store_missing_results_raises(tmp_path: Path) -> None:
    with pytest.raises(AnalysisUnavailableError, match="detect_anomalies.py"):
        AnalysisStore.load(tmp_path)


# אחוזונים וחיפוש לפי שם עובדים
def test_store_get_percentiles_and_find(pipeline: ServerContext) -> None:
    store = AnalysisStore.load(pipeline.processed_dir)
    monster = store.get("pkg/engine.py", 1)
    assert monster is not None and monster["is_anomaly"]
    assert monster["percentiles"]["complexity"] > 95
    assert monster["cluster_profile"]["cluster"] == monster["cluster"]
    assert store.get("pkg/engine.py", 999) is None
    assert [f["lineno"] for f in store.find("process_everything")] == [1]


# --- MCP tools --------------------------------------------------------------

# כל הכלים קיימים ומסומנים כ"קריאה בלבד"
def test_tools_are_registered_read_only(pipeline: ServerContext) -> None:
    async def run() -> list[Any]:
        async with Client(build_server(pipeline)) as client:
            return await client.list_tools()
    tools = {t.name: t for t in asyncio.run(run())}
    assert set(tools) == {
        "get_analysis_overview", "list_anomalies", "find_function", "get_function_details",
        "search_code", "find_similar_functions", "get_refactoring_context",
    }
    assert all(t.annotations.readOnlyHint for t in tools.values())
    assert all(t.description for t in tools.values())


# סקירה כללית ורשימת חריגים
def test_overview_and_list_anomalies(pipeline: ServerContext) -> None:
    overview = call(pipeline, "get_analysis_overview")
    assert overview["n_functions_scored"] == 42
    assert overview["hotspot_files"][0]["file"] == "pkg/engine.py"

    anomalies = call(pipeline, "list_anomalies", {"limit": 3})
    assert anomalies[0]["qualname"] == "process_everything"
    assert call(pipeline, "list_anomalies", {"file": "pkg/nope.py"}) == []


# פרטי פונקציה כוללים את הקוד שלה
def test_function_details_with_source(pipeline: ServerContext) -> None:
    details = call(pipeline, "get_function_details",
                   {"file": "pkg/engine.py", "lineno": 1, "max_source_lines": 5})
    assert details["source"].startswith("def process_everything")
    assert details["source_truncated"] is True
    assert details["source_total_lines"] > 5


# פונקציה שלא קיימת: הודעה מועילה
def test_unknown_function_is_a_helpful_error(pipeline: ServerContext) -> None:
    with pytest.raises(RuntimeError, match="find_function"):
        call(pipeline, "get_function_details", {"file": "pkg/engine.py", "lineno": 999})


# חיפוש לפי משמעות ופונקציות דומות
def test_search_and_similar(pipeline: ServerContext) -> None:
    hits = call(pipeline, "search_code", {"query": "values scaled result total", "k": 3})
    assert len(hits) == 3 and all(h["qualname"].startswith("helper_") for h in hits)
    assert hits[0]["anomaly"] is not None

    similar = call(pipeline, "find_similar_functions",
                   {"file": "pkg/helpers.py", "lineno": 1, "k": 3, "only_non_anomalous": True})
    assert len(similar) == 3
    assert all(not s["anomaly"]["is_anomaly"] for s in similar)
    assert all((s["file"], s["lineno"]) != ("pkg/helpers.py", 1) for s in similar)


# אפשר לסנן קבצי בדיקות מהתוצאות
def test_similar_can_exclude_tests(pipeline: ServerContext) -> None:
    args = {"file": "pkg/engine.py", "lineno": 1, "k": 1}
    with_tests = call(pipeline, "find_similar_functions", args)
    without = call(pipeline, "find_similar_functions", {**args, "exclude_tests": True})
    assert any(s["file"] == "tests/test_helpers.py" for s in with_tests)
    assert all(s["file"] != "tests/test_helpers.py" for s in without)


# ה"תיק" המלא מכיל את כל החלקים
def test_refactoring_context_bundle(pipeline: ServerContext) -> None:
    ctx = call(pipeline, "get_refactoring_context",
               {"file": "pkg/engine.py", "lineno": 1, "n_examples": 2})
    assert ctx["is_anomaly"] and ctx["source"]
    assert len(ctx["healthy_similar_functions"]) <= 2
    assert all("source" in ex for ex in ctx["healthy_similar_functions"])
    assert ctx["source_truncated"] is False  # default limit (1000) sends the whole function


# גבולות הקוד מגיעים מ-config.yaml (ברירת מחדל: 1000 שורות)
def test_context_settings_from_config() -> None:
    assert ContextSettings.from_config({}) == ContextSettings(1000, 3, 60)
    s = ContextSettings.from_config({"refactoring_context": {"source_max_lines": 50}})
    assert (s.source_max_lines, s.n_examples, s.example_max_lines) == (50, 3, 60)


# השרת משתמש בגבולות מההגדרות, ומסמן כשהקוד קוצר
def test_refactoring_context_uses_configured_limits(pipeline: ServerContext) -> None:
    small = ServerContext(
        pipeline.processed_dir, pipeline.store_path, embedder=fake_embedder,
        context_settings=ContextSettings(source_max_lines=5, n_examples=2, example_max_lines=3),
    )
    ctx = call(small, "get_refactoring_context", {"file": "pkg/engine.py", "lineno": 1})
    assert ctx["source_truncated"] is True
    assert len(ctx["source"].splitlines()) == 5 and ctx["source_total_lines"] > 5
    assert 0 < len(ctx["healthy_similar_functions"]) <= 2
    assert all(len(ex["source"].splitlines()) <= 3 for ex in ctx["healthy_similar_functions"])


# בלי נתונים: הכלים אומרים מה להריץ
def test_missing_data_returns_build_hints(tmp_path: Path) -> None:
    empty = ServerContext(tmp_path / "processed", tmp_path / "store", embedder=fake_embedder)
    with pytest.raises(RuntimeError, match="detect_anomalies.py"):
        call(empty, "get_analysis_overview")
    with pytest.raises(RuntimeError, match="build_rag.py"):
        call(empty, "search_code", {"query": "anything"})


# תבניות השאלה המוכנות קיימות
def test_prompts_available(pipeline: ServerContext) -> None:
    async def run() -> tuple[list[str], str]:
        async with Client(build_server(pipeline)) as client:
            names = [p.name for p in await client.list_prompts()]
            prompt = await client.get_prompt("refactor_function", {"file": "a.py", "lineno": 3})
            return names, prompt.messages[0].content.text
    names, text = asyncio.run(run())
    assert set(names) == {"refactor_function", "review_hotspots"}
    assert "a.py:3" in text and "get_refactoring_context" in text
