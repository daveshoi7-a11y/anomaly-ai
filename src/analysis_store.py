"""Read-only access to anomaly-detection results for agents and the dashboard.

Wraps ``function_anomalies.csv`` and ``anomaly_summary.json`` (written by
detect_anomalies.py). All public methods return plain JSON-serializable data.
"""

# בעברית: קורא את תוצאות ה-ML מהקבצים ומגיש אותן לדשבורד ול-MCP.
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

# שמות קבצי התוצאות והעמודות שמחזירים
ANOMALIES_FILE: str = "function_anomalies.csv"
SUMMARY_FILE: str = "anomaly_summary.json"
BUILD_HINT: str = (
    "Run `python src/extract_metrics.py --path <repo_path>` then "
    "`python src/detect_anomalies.py` first."
)
PERCENTILE_COLUMNS: list[str] = ["complexity", "sloc", "comment_ratio"]
RECORD_COLUMNS: list[str] = [
    "file", "name", "qualname", "lineno", "endline", "complexity", "sloc", "loc",
    "comment_ratio", "anomaly_score", "is_anomaly", "risk_z", "top_driver", "top_driver_z", "cluster",
]


class AnalysisUnavailableError(RuntimeError):
    """Anomaly results are missing or unreadable."""


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame -> list of dicts with native Python types (NaN -> None)."""
    return json.loads(df.to_json(orient="records", double_precision=4))


# מחזיק את טבלת התוצאות ואת הסיכום בזיכרון
@dataclass
class AnalysisStore:
    """Anomaly table + model summary, loaded from the processed data directory."""

    functions: pd.DataFrame
    summary: dict[str, Any]

    # טוען את הקבצים מהדיסק (שגיאה ברורה אם חסרים)
    @classmethod
    def load(cls, processed_dir: Path) -> "AnalysisStore":
        """Load results from ``processed_dir``.

        Raises:
            AnalysisUnavailableError: If either output file is missing or unreadable.
        """
        csv_path = processed_dir / ANOMALIES_FILE
        json_path = processed_dir / SUMMARY_FILE
        if not csv_path.is_file() or not json_path.is_file():
            raise AnalysisUnavailableError(f"No anomaly results in {processed_dir}. {BUILD_HINT}")
        try:
            functions = pd.read_csv(csv_path)
            summary = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, pd.errors.ParserError) as e:
            raise AnalysisUnavailableError(f"Could not read anomaly results: {e}. {BUILD_HINT}") from e

        # בונה שם מלא: "מחלקה.פונקציה"
        classname = functions["classname"].fillna("").astype(str)
        functions["qualname"] = (classname + ".").where(classname != "", "") + functions["name"]
        return cls(functions=functions, summary=summary)

    # מתי הקבצים עודכנו - כדי לדעת מתי לטעון מחדש
    @staticmethod
    def results_mtime(processed_dir: Path) -> float:
        """Latest modification time of the result files (0 if missing); used for reloading."""
        paths = [processed_dir / ANOMALIES_FILE, processed_dir / SUMMARY_FILE]
        return max((p.stat().st_mtime for p in paths if p.is_file()), default=0.0)

    # תמונה כללית: כמה נבדקו, כמה חריגים, ולמה
    def overview(self, top_files: int = 10) -> dict[str, Any]:
        """Headline counts, model settings, cluster profiles and the worst files."""
        s = self.summary
        return {
            "n_functions_scored": s["n_functions"],
            "n_anomalies": s["n_anomalies"],
            "n_outliers": s.get("n_outliers"),
            "risk_directions": s.get("risk_directions"),
            "n_excluded_small": s.get("n_excluded_small", 0),
            "min_sloc": s.get("min_sloc"),
            "features": s["features"],
            "anomalies_by_driver": (
                self.functions.loc[self.functions["is_anomaly"], "top_driver"]
                .value_counts().to_dict()
            ),
            "clusters": s["kmeans"]["clusters"],
            "pca_explained_variance": s["pca"]["explained_variance_ratio"],
            "hotspot_files": self.file_hotspots(top_files),
        }

    # הקבצים עם הכי הרבה פונקציות חריגות
    def file_hotspots(self, limit: int = 10) -> list[dict[str, Any]]:
        """Files ranked by number of anomalous functions, then by worst score."""
        grouped = (
            self.functions.groupby("file")
            .agg(
                n_functions=("name", "size"),
                n_anomalies=("is_anomaly", "sum"),
                max_anomaly_score=("anomaly_score", "max"),
                max_complexity=("complexity", "max"),
            )
            .reset_index()
        )
        grouped = grouped[grouped["n_anomalies"] > 0]
        ranked = grouped.sort_values(["n_anomalies", "max_anomaly_score"], ascending=False)
        return _records(ranked.head(limit))

    # רשימת החריגים, מהגרוע ביותר (אפשר לסנן)
    def top_anomalies(
        self, limit: int = 10, file: str | None = None, top_driver: str | None = None
    ) -> list[dict[str, Any]]:
        """Flagged functions, most anomalous first, optionally filtered."""
        df = self.functions[self.functions["is_anomaly"]]
        if file:
            df = df[df["file"] == file]
        if top_driver:
            df = df[df["top_driver"] == top_driver]
        return _records(df.sort_values("anomaly_score", ascending=False)[RECORD_COLUMNS].head(limit))

    # כל הפרטים על פונקציה אחת
    def get(self, file: str, lineno: int) -> dict[str, Any] | None:
        """One function's metrics and anomaly results, plus percentile ranks.

        ``percentiles`` gives, per metric, the share (0-100) of scored functions
        with a strictly lower value.
        """
        match = self.functions[(self.functions["file"] == file) & (self.functions["lineno"] == lineno)]
        if match.empty:
            return None
        record = _records(match[RECORD_COLUMNS])[0]
        row = match.iloc[0]
        # אחוזון: מכמה אחוז מהפונקציות הערך הזה גבוה יותר
        record["percentiles"] = {
            col: round(float((self.functions[col] < row[col]).mean() * 100), 1)
            for col in PERCENTILE_COLUMNS
        }
        cluster_profiles = {c["cluster"]: c for c in self.summary["kmeans"]["clusters"]}
        record["cluster_profile"] = cluster_profiles.get(int(row["cluster"]))
        return record

    # חיפוש פונקציה לפי שם
    def find(self, name: str, file: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Functions whose name or ``Class.method`` qualname equals ``name``."""
        df = self.functions
        df = df[(df["name"] == name) | (df["qualname"] == name)]
        if file:
            df = df[df["file"] == file]
        return _records(df.sort_values("anomaly_score", ascending=False)[RECORD_COLUMNS].head(limit))

    # סטטוס קצר: חריגה או לא (לתוצאות חיפוש)
    def status(self, file: str, lineno: int) -> dict[str, Any] | None:
        """Compact anomaly status for annotating search results (None if not scored)."""
        match = self.functions[(self.functions["file"] == file) & (self.functions["lineno"] == lineno)]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "is_anomaly": bool(row["is_anomaly"]),
            "anomaly_score": round(float(row["anomaly_score"]), 4),
            "complexity": int(row["complexity"]),
            "sloc": int(row["sloc"]),
        }
