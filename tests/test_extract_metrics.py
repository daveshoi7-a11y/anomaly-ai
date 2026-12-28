"""Tests for src/extract_metrics.py."""

# בעברית: בדיקות לשלב המדידה (radon).
from pathlib import Path

import pandas as pd
import pytest

from src.extract_metrics import extract_metrics, find_source_files, is_test_file, main

SIMPLE = '''\
def add(a, b):
    """Add two numbers."""
    return a + b
'''

COMPLEX = '''\
# Branchy helper
def classify(x):
    if x < 0:
        return "neg"
    elif x == 0:
        return "zero"
    for i in range(x):
        if i % 2 and i > 3:
            return "odd"
    return "pos"


class Shape:
    def area(self):
        return 0
'''


# יוצר פרויקט קטן לדוגמה בתיקייה זמנית
@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "simple.py").write_text(SIMPLE)
    (tmp_path / "pkg" / "complex.py").write_text(COMPLEX)
    (tmp_path / "broken.py").write_text("def oops(:\n    pass\n")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "ignored.py").write_text(SIMPLE)
    (tmp_path / "notes.txt").write_text("not python")
    return tmp_path


# מזהה נכון קבצי בדיקות
def test_is_test_file() -> None:
    assert is_test_file("tests/test_x.py")
    assert is_test_file("pkg/tests/helpers.py")
    assert is_test_file("pkg/test_x.py")
    assert is_test_file("pkg/x_test.py")
    assert not is_test_file("pkg/testing_utils.py")
    assert not is_test_file("pkg/contest.py")


# אפשר לדלג על קבצי בדיקות
def test_find_source_files_can_exclude_tests(tmp_path: Path) -> None:
    for rel in ["pkg/core.py", "pkg/test_core.py", "tests/helpers.py"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x = 1\n")
    found = [p.relative_to(tmp_path).as_posix()
             for p in find_source_files(tmp_path, [".py"], [], exclude_tests=True)]
    assert found == ["pkg/core.py"]
    assert len(find_source_files(tmp_path, [".py"], [])) == 3


# רק קבצי .py, בלי תיקיות שהוחרגו
def test_find_source_files_filters_extension_and_excluded_dirs(sample_repo: Path) -> None:
    files = [p.relative_to(sample_repo).as_posix()
             for p in find_source_files(sample_repo, [".py"], ["venv"])]
    assert files == ["broken.py", "pkg/complex.py", "pkg/simple.py"]


# המדדים של כל פונקציה נכונים
def test_function_metrics(sample_repo: Path) -> None:
    result = extract_metrics(sample_repo, [".py"], ["venv"])
    funcs = result.functions.set_index("name")

    assert set(funcs.index) == {"add", "classify", "area"}
    assert funcs.loc["add", "complexity"] == 1
    # 1 base + if + elif + for + if + `and` = 6
    assert funcs.loc["classify", "complexity"] == 6
    assert funcs.loc["area", "is_method"]
    assert funcs.loc["area", "classname"] == "Shape"
    assert funcs.loc["add", "loc"] == 3
    # docstring counts toward comment_ratio only if multi-line; single-line one does not
    assert funcs.loc["add", "comment_ratio"] == 0.0


# מקרים מסובכים: סוף פונקציה על כמה שורות
def test_multiline_final_statement_and_flush_left_string(tmp_path: Path) -> None:
    # radon's own endline would stop at line 4; the string's column-0 lines broke dedent.
    (tmp_path / "m.py").write_text(
        "class C:\n"
        "    def check(self):\n"
        "        if self.x:\n"
        "            raise ValueError(\n"
        '                f"bad {self.x}"\n'
        "            )\n"
        "        return '''\n"
        "flush left\n"
        "'''\n"
    )
    row = extract_metrics(tmp_path, [".py"], []).functions.iloc[0]
    assert row["endline"] == 9
    assert row["loc"] == 8
    assert pd.notna(row["sloc"])


# המדדים ברמת הקובץ נכונים
def test_file_metrics(sample_repo: Path) -> None:
    result = extract_metrics(sample_repo, [".py"], ["venv"])
    files = result.files.set_index("file")

    assert set(files.index) == {"pkg/simple.py", "pkg/complex.py"}
    row = files.loc["pkg/complex.py"]
    assert row["n_functions"] == 2
    assert row["max_complexity"] == 6
    assert row["comments"] == 1
    assert row["comment_ratio"] == pytest.approx(1 / row["loc"])
    assert 0 <= row["maintainability_index"] <= 100


# קובץ עם שגיאת תחביר מדולג
def test_syntax_errors_are_skipped(sample_repo: Path) -> None:
    result = extract_metrics(sample_repo, [".py"], ["venv"])
    assert result.skipped == ["broken.py"]


# הרצה משורת הפקודה יוצרת קבצי CSV
def test_cli_writes_csvs(sample_repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert main(["--path", str(sample_repo), "--output-dir", str(out)]) == 0
    assert len(pd.read_csv(out / "function_metrics.csv")) == 3
    assert len(pd.read_csv(out / "file_metrics.csv")) == 2


# תיקייה שלא קיימת: שגיאה ברורה
def test_cli_rejects_missing_path(tmp_path: Path) -> None:
    assert main(["--path", str(tmp_path / "nope")]) == 1
