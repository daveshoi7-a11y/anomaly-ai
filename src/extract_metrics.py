"""Feature engineering: extract code metrics from a repository with radon.

In plain words: this is the "measuring tape". It reads every Python file and,
for every function, records:
    - complexity: how many different paths the code can take (each if / for /
      while / and / or adds one). 1 = a straight line; 20+ = hard to follow.
    - loc / sloc: total lines, and lines that are actual code.
    - comment_ratio: what share of the lines are comments or docstrings.
Nothing is judged here; the numbers are handed to detect_anomalies.py.

Produces two tables:
    - functions: one row per function/method (the unit used for anomaly detection)
    - files: one row per source file (aggregate metrics + maintainability index)

Usage:
    python src/extract_metrics.py --path <repo_path>
"""

# בעברית: "סרגל המדידה" - מודד כל פונקציה: מורכבות, שורות ואחוז הערות.
import argparse
import ast
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from radon.complexity import cc_visit
from radon.metrics import mi_visit
from radon.raw import Module, analyze

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

# שמות העמודות בטבלאות התוצאה (פונקציות וקבצים)
FUNCTION_COLUMNS: list[str] = [
    "file", "name", "classname", "is_method", "lineno", "endline",
    "complexity", "loc", "sloc", "comments", "multi", "blank", "comment_ratio",
]
FILE_COLUMNS: list[str] = [
    "file", "loc", "lloc", "sloc", "comments", "multi", "blank", "comment_ratio",
    "n_functions", "avg_complexity", "max_complexity", "maintainability_index",
]


@dataclass
class ExtractionResult:
    """Metric tables plus the files that could not be parsed."""

    functions: pd.DataFrame
    files: pd.DataFrame
    skipped: list[str] = field(default_factory=list)


# איזה חלק מהשורות הן הערות (0 עד 1)
def comment_ratio(raw: Module) -> float:
    """Share of lines that are comments or multi-line strings (radon's "(C + M) % L")."""
    return (raw.comments + raw.multi) / raw.loc if raw.loc else 0.0


# האם זה קובץ בדיקות? (כדי לדלג עליו)
def is_test_file(path: str) -> bool:
    """True for files under a tests/test directory or named test_*.py / *_test.py."""
    parts = Path(path).parts
    name = parts[-1] if parts else ""
    return (
        any(p in {"tests", "test"} for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


# מוצא את כל קבצי הפייתון, בלי התיקיות שהוחרגו
def find_source_files(
    root: Path, extensions: list[str], exclude_dirs: list[str], exclude_tests: bool = False
) -> list[Path]:
    """Return source files under ``root``, skipping excluded directory names
    and, if ``exclude_tests``, test files (see :func:`is_test_file`)."""
    excluded = set(exclude_dirs)
    return sorted(
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix in extensions
        and not excluded.intersection(p.relative_to(root).parts[:-1])
        and not (exclude_tests and is_test_file(p.relative_to(root).as_posix()))
    )


# מוצא את השורה האחרונה המדויקת של כל פונקציה
def _function_end_lines(tree: ast.Module) -> dict[int, int]:
    """Map each function's ``def`` line to its true last line.

    radon's ``endline`` stops at the first line of a function's final statement,
    truncating functions that end in a multi-line call or string; ``ast`` is exact.
    """
    return {
        node.lineno: node.end_lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno
    }


# סופר שורות קוד / הערות / ריקות בפונקציה אחת
def _segment_raw(lines: list[str], lineno: int, endline: int) -> Module | None:
    """Run raw metrics on one function's source lines; None if it can't be tokenized.

    The segment is not dedented: multi-line strings flush with column 0 would break it.
    """
    try:
        return analyze("\n".join(lines[lineno - 1:endline]))
    except Exception:  # radon raises varied tokenizer errors on odd snippets
        return None


# מודד קובץ אחד: שורה לכל פונקציה + שורה לקובץ כולו
def analyze_source(source: str, rel_path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute function-level rows and the file-level row for one source file.

    Raises:
        SyntaxError: If the source is not valid Python.
    """
    # radon reads the code and reports every function with its complexity.
    # Python's own parser (ast) gives the exact last line of each function.
    end_lines = _function_end_lines(ast.parse(source))
    blocks = [b for b in cc_visit(source) if not hasattr(b, "methods")]  # drop Class rows
    lines = source.splitlines()

    function_rows: list[dict[str, Any]] = []
    for block in blocks:
        # Cut out just this function's lines and count code / comment / blank lines.
        endline = end_lines.get(block.lineno, block.endline)
        raw = _segment_raw(lines, block.lineno, endline)
        if raw is None:
            logger.debug("Raw metrics unavailable for %s:%s", rel_path, block.name)
        function_rows.append({
            "file": rel_path,
            "name": block.name,
            "classname": block.classname,
            "is_method": block.is_method,
            "lineno": block.lineno,
            "endline": endline,
            "complexity": block.complexity,
            "loc": raw.loc if raw else endline - block.lineno + 1,
            "sloc": raw.sloc if raw else None,
            "comments": raw.comments if raw else None,
            "multi": raw.multi if raw else None,
            "blank": raw.blank if raw else None,
            "comment_ratio": comment_ratio(raw) if raw else None,
        })

    # מדדים לקובץ כולו (ממוצע ומקסימום מורכבות ועוד)
    file_raw = analyze(source)
    complexities = [b.complexity for b in blocks]
    file_row: dict[str, Any] = {
        "file": rel_path,
        "loc": file_raw.loc,
        "lloc": file_raw.lloc,
        "sloc": file_raw.sloc,
        "comments": file_raw.comments,
        "multi": file_raw.multi,
        "blank": file_raw.blank,
        "comment_ratio": comment_ratio(file_raw),
        "n_functions": len(blocks),
        "avg_complexity": sum(complexities) / len(complexities) if complexities else 0.0,
        "max_complexity": max(complexities, default=0),
        "maintainability_index": mi_visit(source, multi=True),
    }
    return function_rows, file_row


# עובר על כל הקבצים ובונה את שתי הטבלאות
def extract_metrics(
    root: Path, extensions: list[str], exclude_dirs: list[str], exclude_tests: bool = False
) -> ExtractionResult:
    """Walk ``root`` and build the function- and file-level metric tables."""
    function_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    skipped: list[str] = []

    for path in find_source_files(root, extensions, exclude_dirs, exclude_tests):
        rel_path = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8", errors="replace")
        try:
            funcs, file_row = analyze_source(source, rel_path)
        # קובץ עם שגיאת תחביר - מדלגים עליו וממשיכים
        except SyntaxError as e:
            logger.warning("Skipping %s (syntax error: %s)", rel_path, e.msg)
            skipped.append(rel_path)
            continue
        function_rows.extend(funcs)
        file_rows.append(file_row)

    return ExtractionResult(
        functions=pd.DataFrame(function_rows, columns=FUNCTION_COLUMNS),
        files=pd.DataFrame(file_rows, columns=FILE_COLUMNS),
        skipped=skipped,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Extract code metrics from a repository.")
    parser.add_argument("--path", type=Path, required=True, help="Repository to analyze.")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Where to write the CSVs (default: paths.processed_data from config).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path.")
    return parser.parse_args(argv)


# נקודת הכניסה: מודד ושומר את התוצאות לקבצי CSV
def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    config = load_config(args.config)
    fe_config = config.get("feature_extraction", {})

    root: Path = args.path.resolve()
    if not root.is_dir():
        logger.error("Not a directory: %s", root)
        return 1

    result = extract_metrics(
        root,
        extensions=fe_config.get("include_extensions", [".py"]),
        exclude_dirs=fe_config.get("exclude_dirs", []),
        exclude_tests=fe_config.get("exclude_tests", False),
    )

    output_dir: Path = args.output_dir or PROJECT_ROOT / config["paths"]["processed_data"]
    output_dir.mkdir(parents=True, exist_ok=True)
    # שמירת התוצאות בתיקייה data/processed
    result.functions.to_csv(output_dir / "function_metrics.csv", index=False)
    result.files.to_csv(output_dir / "file_metrics.csv", index=False)

    logger.info(
        "Analyzed %d files, %d functions (%d skipped) -> %s",
        len(result.files), len(result.functions), len(result.skipped), output_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
