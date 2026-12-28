"""Tests for src/pipeline.py (all three steps, fake embedder)."""

# בעברית: בדיקות ל"כפתור האחד" שמריץ את כל השלבים.
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import build_rag, pipeline
from src.analysis_store import AnalysisStore
from src.config import PROJECT_ROOT
from src.rag_retrieval import CodeSearcher
from tests.test_mcp_server import monster_function, simple_function
from tests.test_rag import fake_embedder


# פרויקט קטן + מודל AI מזויף (מהיר, בלי הורדה)
@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "helpers.py").write_text("\n\n".join(simple_function(i) for i in range(20)))
    (repo / "engine.py").write_text(monster_function())

    config = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text())
    config["paths"]["processed_data"] = str(tmp_path / "processed")
    config["paths"]["vector_store"] = str(tmp_path / "vs")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    monkeypatch.setattr(build_rag, "load_embedder", lambda *a, **k: fake_embedder)
    return repo, config_path, tmp_path


# כל שלושת השלבים רצים ויוצרים תוצאות
def test_pipeline_runs_all_steps(setup: tuple[Path, Path, Path]) -> None:
    repo, config_path, tmp_path = setup
    assert pipeline.main(["--path", str(repo), "--config", str(config_path)]) == 0

    store = AnalysisStore.load(tmp_path / "processed")
    assert store.summary["n_functions"] == 21
    searcher = CodeSearcher(tmp_path / "vs" / build_rag.CHROMA_SUBDIR, embedder=fake_embedder)
    assert searcher.count() == 21


# אפשר לדלג על בניית האינדקס
def test_pipeline_skip_index(setup: tuple[Path, Path, Path]) -> None:
    repo, config_path, tmp_path = setup
    assert pipeline.main(["--path", str(repo), "--config", str(config_path), "--skip-index"]) == 0
    assert (tmp_path / "processed" / "function_anomalies.csv").is_file()
    assert not (tmp_path / "vs").exists()


# אם שלב נכשל - עוצרים
def test_pipeline_stops_on_failure(setup: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    repo, config_path, _ = setup
    calls: list[str] = []

    def failing(argv: Any) -> int:
        calls.append("detect")
        return 1

    monkeypatch.setattr(pipeline.detect_anomalies, "main", failing)
    monkeypatch.setattr(pipeline.build_rag, "main", lambda argv: calls.append("index") or 0)
    assert pipeline.main(["--path", str(repo), "--config", str(config_path)]) == 1
    assert calls == ["detect"]


# תיקייה שלא קיימת: שגיאה ברורה
def test_pipeline_rejects_missing_folder(tmp_path: Path) -> None:
    assert pipeline.main(["--path", str(tmp_path / "nope")]) == 1
