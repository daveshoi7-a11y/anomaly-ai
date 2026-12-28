"""Tests for src/detect_anomalies.py."""

# בעברית: בדיקות לשלב ה-ML (זיהוי החריגות).
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.detect_anomalies import (
    DEFAULT_FEATURES,
    DEFAULT_LOG_FEATURES,
    DetectionSettings,
    choose_k,
    risk_deviation,
    detect_anomalies,
    main,
)


# יוצר טבלת מדידות מזויפת: הרבה פונקציות רגילות + אחת ענקית
def make_metrics(n_normal: int = 200, seed: int = 0) -> pd.DataFrame:
    """Small, well-behaved functions plus one obvious monster."""
    rng = np.random.default_rng(seed)
    sloc = rng.integers(5, 25, n_normal)
    rows = pd.DataFrame({
        "file": "pkg/mod.py",
        "name": [f"f{i}" for i in range(n_normal)],
        "complexity": rng.integers(1, 5, n_normal),
        "sloc": sloc,
        "loc": sloc + 2,
        "comment_ratio": rng.uniform(0.0, 0.3, n_normal).round(3),
    })
    monster = pd.DataFrame([{
        "file": "pkg/big.py", "name": "monster",
        "complexity": 80, "sloc": 600, "loc": 650, "comment_ratio": 0.0,
    }])
    return pd.concat([rows, monster], ignore_index=True)


# הגדרות ברירת מחדל לבדיקות
@pytest.fixture
def settings() -> DetectionSettings:
    return DetectionSettings(features=DEFAULT_FEATURES, log_features=DEFAULT_LOG_FEATURES)


# הפונקציה הענקית צריכה לקבל את הציון הכי גבוה
def test_monster_function_ranks_first(settings: DetectionSettings) -> None:
    result = detect_anomalies(make_metrics(), settings)
    top = result.functions.iloc[0]
    assert top["name"] == "monster"
    assert top["is_anomaly"]
    assert top["top_driver"] in {"complexity", "sloc"}
    assert top["top_driver_z"] > 3


# בודק שכל העמודות והסיכום נוצרו
def test_output_columns_and_summary(settings: DetectionSettings) -> None:
    result = detect_anomalies(make_metrics(), settings)
    df = result.functions
    for col in ["anomaly_score", "is_anomaly", "pc1", "pc2", "cluster", "complexity_density"]:
        assert col in df.columns
    assert df["anomaly_score"].is_monotonic_decreasing

    s = result.summary
    assert s["n_functions"] == 201
    assert s["n_anomalies"] == int(df["is_anomaly"].sum())
    assert s["n_anomalies"] <= s["n_outliers"]
    assert not (df["is_anomaly"] & ~df["is_outlier"]).any()
    assert 2 <= s["kmeans"]["k"] <= 8
    assert sum(c["size"] for c in s["kmeans"]["clusters"]) == 201
    assert len(s["pca"]["explained_variance_ratio"]) == 2
    json.dumps(s)  # must be serializable


# הרבה הערות זה חריג, אבל לא "רע" - לא מסומן
def test_heavily_commented_outlier_is_not_flagged(settings: DetectionSettings) -> None:
    df = make_metrics()
    df.loc[len(df)] = {"file": "pkg/doc.py", "name": "documented", "complexity": 1,
                       "sloc": 6, "loc": 40, "comment_ratio": 0.95}
    f = detect_anomalies(df, settings).functions.set_index("name")
    assert f.loc["documented", "is_outlier"]       # rare...
    assert not f.loc["documented", "is_anomaly"]   # ...but not a code smell
    assert f.loc["monster", "is_anomaly"]


# בודק את כיווני הסיכון (גבוה / נמוך)
def test_risk_deviation_directions() -> None:
    X = np.array([[2.0, -2.0, -3.0]])
    risk = risk_deviation(X, ["a", "b", "c"], {"a": "high", "b": "low"})
    assert risk.tolist() == [[2.0, 2.0, 3.0]]  # c is two-sided


# שורות עם ערכים חסרים מוסרות
def test_rows_with_missing_metrics_are_dropped(settings: DetectionSettings) -> None:
    df = make_metrics()
    df.loc[0, "comment_ratio"] = None
    result = detect_anomalies(df, settings)
    assert result.summary["n_dropped_incomplete"] == 1
    assert len(result.functions) == 200


# פונקציות קטנות מדי לא נבדקות
def test_small_functions_are_excluded(settings: DetectionSettings) -> None:
    df = make_metrics()
    df.loc[:9, "sloc"] = 1
    result = detect_anomalies(df, settings)
    assert result.summary["n_excluded_small"] == 10
    assert (result.functions["sloc"] >= settings.min_sloc).all()


# מעט מדי פונקציות = שגיאה ברורה
def test_too_few_rows_raises(settings: DetectionSettings) -> None:
    with pytest.raises(ValueError):
        detect_anomalies(make_metrics().head(1), settings)


# כל הנקודות זהות: קבוצה אחת בלבד
def test_choose_k_falls_back_with_identical_points() -> None:
    k, scores = choose_k(np.zeros((5, 3)), 2, 8, random_state=0)
    assert k == 1 and scores == {}


# הגדרות חסרות מקבלות ברירת מחדל
def test_settings_from_config_defaults() -> None:
    s = DetectionSettings.from_config({"contamination": 0.1, "kmeans_k_range": [3, 5]})
    assert s.contamination == 0.1
    assert (s.k_min, s.k_max) == (3, 5)
    assert s.features == DEFAULT_FEATURES


# הרצה משורת הפקודה יוצרת את קבצי התוצאות
def test_cli_writes_outputs(tmp_path: Path) -> None:
    input_csv = tmp_path / "function_metrics.csv"
    make_metrics().to_csv(input_csv, index=False)
    out = tmp_path / "out"

    assert main(["--input", str(input_csv), "--output-dir", str(out)]) == 0
    anomalies = pd.read_csv(out / "function_anomalies.csv")
    assert anomalies.iloc[0]["name"] == "monster"
    assert json.loads((out / "anomaly_summary.json").read_text())["n_functions"] == 201


# בלי קובץ קלט: שגיאה ולא קריסה
def test_cli_missing_input_returns_error(tmp_path: Path) -> None:
    assert main(["--input", str(tmp_path / "nope.csv")]) == 1
