"""Smoke tests for the Streamlit dashboard (app.py) using Streamlit's AppTest."""

# בעברית: בדיקות לדשבורד - שהעמוד נטען בלי שגיאות.
import json
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from src.build_rag import CHROMA_SUBDIR, build_index, chunk_repository
from src.config import PROJECT_ROOT
from src.detect_anomalies import DEFAULT_FEATURES, DEFAULT_LOG_FEATURES, DetectionSettings, detect_anomalies
from src.extract_metrics import extract_metrics
from tests.test_mcp_server import monster_function, simple_function
from tests.test_rag import fake_embedder

APP = str(PROJECT_ROOT / "app.py")


# יוצר קובץ הגדרות זמני לבדיקה
def write_config(tmp_path: Path, processed: Path, vector_store: Path) -> Path:
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text())
    config["paths"]["processed_data"] = str(processed)  # absolute paths override PROJECT_ROOT
    config["paths"]["vector_store"] = str(vector_store)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


# מכין נתוני דמה ותיקייה זמנית לדשבורד
@pytest.fixture
def app_config(tmp_path: Path) -> Path:
    repo = tmp_path / "repo" / "pkg"
    repo.mkdir(parents=True)
    (repo / "helpers.py").write_text("\n\n".join(simple_function(i) for i in range(30)))
    (repo / "engine.py").write_text(monster_function())
    root = repo.parent

    processed = tmp_path / "processed"
    processed.mkdir()
    settings = DetectionSettings(features=DEFAULT_FEATURES, log_features=DEFAULT_LOG_FEATURES)
    result = detect_anomalies(extract_metrics(root, [".py"], []).functions, settings)
    result.functions.to_csv(processed / "function_anomalies.csv", index=False)
    (processed / "anomaly_summary.json").write_text(json.dumps(result.summary))

    chunks, _ = chunk_repository(root, [".py"], [])
    vector_store = tmp_path / "vs"
    build_index(chunks, fake_embedder, vector_store / CHROMA_SUBDIR,
                collection_metadata={"embedding_model": "fake", "source": str(root)})
    return write_config(tmp_path, processed, vector_store)


# מריץ את הדשבורד בתוך הבדיקה
def run_app(config: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("ANOMALY_AI_CONFIG", str(config))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


# בודק שכל ארבע הלשוניות מוצגות
def test_dashboard_renders_all_tabs(app_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = run_app(app_config, monkeypatch)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Overview", "Anomaly map", "Function explorer", "Code search"]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Functions scored"] == "31"
    assert metrics["Complexity"]  # explorer shows the top flagged function by default
    assert any("process_everything" in s.value for s in at.subheader)
    assert any(b.label.startswith("Ask Claude") for b in at.button)


# בלי נתונים: מוצגות הוראות הפעלה במקום שגיאה
def test_dashboard_without_data_shows_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path, tmp_path / "none", tmp_path / "none_vs")
    at = run_app(config, monkeypatch)
    assert not at.exception
    assert any("No analysis results yet" in i.value for i in at.info)
