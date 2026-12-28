"""Tests for src/build_rag.py and src/rag_retrieval.py (fake embedder, no model download)."""

# בעברית: בדיקות לבניית אינדקס החיפוש ולחיפוש עצמו.
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from src.build_rag import build_index, chunk_repository, chunk_source
from src.rag_retrieval import CodeSearcher, VectorStoreUnavailableError

SOURCE = '''\
import functools


def parse_config(path):
    """Read a YAML configuration file."""
    def helper():
        return path
    return helper()


class Shape:
    @functools.cache
    def area(self):
        return 0

    class Inner:
        async def fetch_remote(self):
            return None


try:
    from fast_lib import speedup
except ImportError:
    def speedup(x):
        return x
'''

GEOMETRY = '''\
def circle_area(radius):
    return 3.14159 * radius * radius
'''


# "מודל" מזויף ומהיר: הופך מילים למספרים בלי AI אמיתי
def fake_embedder(texts: list[str], dim: int = 64) -> np.ndarray:
    """Bag-of-words hashing: texts sharing words get similar vectors."""
    out = np.zeros((len(texts), dim))
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[row, zlib.crc32(word.encode()) % dim] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


# פרויקט קטן לדוגמה
@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "core.py").write_text(SOURCE)
    (root / "pkg" / "geometry.py").write_text(GEOMETRY)
    (root / "bad.py").write_text("def broken(:\n")
    return root


# בונה אינדקס ומחזיר כלי חיפוש
@pytest.fixture
def searcher(repo: Path, tmp_path: Path) -> CodeSearcher:
    chunks, _ = chunk_repository(repo, [".py"], [])
    store = tmp_path / "store"
    build_index(chunks, fake_embedder, store, collection_metadata={"embedding_model": "fake"})
    return CodeSearcher(store, embedder=fake_embedder)


# פירוק נכון לפונקציות, מתודות ופונקציות פנימיות
def test_chunk_source_functions_methods_and_nesting() -> None:
    chunks = chunk_source(SOURCE, "pkg/core.py")
    assert [c.qualname for c in chunks] == [
        "parse_config", "Shape.area", "Shape.Inner.fetch_remote", "speedup",
    ]  # speedup is defined inside try/except

    parse = chunks[0]
    assert (parse.lineno, parse.endline) == (4, 8)
    assert "def helper" in parse.source  # nested function stays in its parent
    assert parse.chunk_id == "pkg/core.py::4"

    area = chunks[1]
    assert area.lineno == 13 and area.classname == "Shape"
    assert area.source.startswith("    @functools.cache")  # decorator included


# קובץ עם שגיאת תחביר מדולג
def test_chunk_repository_skips_syntax_errors(repo: Path) -> None:
    chunks, skipped = chunk_repository(repo, [".py"], [])
    assert skipped == ["bad.py"]
    assert len(chunks) == 5


# בנייה מחדש מחליפה את האינדקס הישן
def test_build_index_replaces_existing_collection(repo: Path, tmp_path: Path) -> None:
    chunks, _ = chunk_repository(repo, [".py"], [])
    store = tmp_path / "store"
    assert build_index(chunks, fake_embedder, store) == 5
    assert build_index(chunks[:1], fake_embedder, store) == 1


# התוצאה הרלוונטית מופיעה ראשונה
def test_semantic_search_ranks_relevant_chunk_first(searcher: CodeSearcher) -> None:
    hits = searcher.search("circle radius area", k=2)
    assert hits[0].qualname == "circle_area"
    assert hits[0].score is not None and hits[0].score > hits[1].score


# חיפוש בקובץ מסוים בלבד
def test_search_file_filter(searcher: CodeSearcher) -> None:
    hits = searcher.search("area", k=5, file="pkg/core.py")
    assert hits and all(h.file == "pkg/core.py" for h in hits)


# שליפה לפי מיקום ולפי שם
def test_get_by_location_and_name(searcher: CodeSearcher) -> None:
    hit = searcher.get("pkg/core.py", 13)
    assert hit is not None and hit.qualname == "Shape.area"
    assert searcher.get("pkg/core.py", 999) is None

    found = searcher.find_by_name("parse_config")
    assert [h.id for h in found] == ["pkg/core.py::4"]
    assert searcher.find_by_name("parse_config", file="pkg/geometry.py") == []
    assert searcher.info["embedding_model"] == "fake"
    assert searcher.count() == 5


# אין אינדקס: הודעה מועילה
def test_missing_store_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(VectorStoreUnavailableError, match="build_rag.py"):
        CodeSearcher(tmp_path / "nope")


# אין "טבלה" באינדקס: הודעה מועילה
def test_missing_collection_raises_helpful_error(repo: Path, tmp_path: Path) -> None:
    store = tmp_path / "store"
    build_index([], fake_embedder, store, collection_name="other_name")
    with pytest.raises(VectorStoreUnavailableError, match="not found"):
        CodeSearcher(store)
