"""ML anomaly detection on function-level code metrics.

Finds functions whose metrics are unusual compared with the rest of the same
codebase, and flags only those that deviate in a risky direction (more complex,
longer, fewer comments).

Reads ``function_metrics.csv`` (from extract_metrics.py) and adds:
    - anomaly_score / is_outlier: Isolation Forest (higher score = more unusual)
    - is_anomaly / risk_z: outliers that are also worse than typical (the flag)
    - top_driver / top_driver_z: the feature that deviates most in the bad direction
    - pc1, pc2, ...: PCA projection for visualization
    - cluster: K-Means group, with k picked by silhouette score

Writes ``function_anomalies.csv`` and ``anomaly_summary.json`` to the processed data dir.

Usage:
    python src/detect_anomalies.py [--input <csv>] [--output-dir <dir>]
"""

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

DEFAULT_FEATURES: list[str] = ["complexity", "sloc", "comment_ratio"]
DEFAULT_LOG_FEATURES: list[str] = ["complexity", "sloc"]
# Which way a feature has to deviate to count as a code smell. Features not
# listed are two-sided. Unusually small/simple or heavily commented code is rare
# but harmless, so it is not flagged.
DEFAULT_RISK_DIRECTIONS: dict[str, str] = {"complexity": "high", "sloc": "high", "comment_ratio": "low"}
SILHOUETTE_SAMPLE: int = 5000  # silhouette is O(n^2); score a sample on large repos


@dataclass
class DetectionSettings:
    """Model hyperparameters (mirrors the ``anomaly_detection`` config section)."""

    features: list[str]
    log_features: list[str]
    min_sloc: int = 5
    risk_directions: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_RISK_DIRECTIONS))
    min_risk_z: float = 1.0
    contamination: float = 0.05
    n_estimators: int = 200
    pca_components: int = 2
    k_min: int = 2
    k_max: int = 8
    random_state: int = 42

    @classmethod
    def from_config(cls, section: dict[str, Any]) -> "DetectionSettings":
        """Build settings from the config dict, falling back to defaults."""
        k_min, k_max = section.get("kmeans_k_range", [2, 8])
        return cls(
            features=section.get("features", DEFAULT_FEATURES),
            log_features=section.get("log_features", DEFAULT_LOG_FEATURES),
            min_sloc=section.get("min_sloc", 5),
            risk_directions=section.get("risk_directions", dict(DEFAULT_RISK_DIRECTIONS)),
            min_risk_z=section.get("min_risk_z", 1.0),
            contamination=section.get("contamination", 0.05),
            n_estimators=section.get("n_estimators", 200),
            pca_components=section.get("pca_components", 2),
            k_min=k_min,
            k_max=k_max,
            random_state=section.get("random_state", 42),
        )


@dataclass
class DetectionResult:
    """Annotated function table plus a JSON-serializable model summary."""

    functions: pd.DataFrame
    summary: dict[str, Any]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with derived feature columns added."""
    out = df.copy()
    out["complexity_density"] = out["complexity"] / out["sloc"].clip(lower=1)
    return out


def build_feature_matrix(df: pd.DataFrame, settings: DetectionSettings) -> np.ndarray:
    """Select features, log-transform the skewed ones, and standardize."""
    features = df[settings.features].astype(float).copy()
    # Size and complexity are heavily right-skewed; log1p tames the tail.
    for col in settings.log_features:
        features[col] = np.log1p(features[col])
    return StandardScaler().fit_transform(features.to_numpy())


def risk_deviation(
    X: np.ndarray, features: list[str], directions: dict[str, str]
) -> np.ndarray:
    """Standardized deviation of each feature in its risky direction.

    "high" keeps z as is, "low" flips its sign, unlisted features use |z|.
    Positive values mean "worse than typical".
    """
    # Example: complexity z = +3 (much more complex) -> risk +3, bad.
    #          comment_ratio z = +3 (many comments)  -> risk -3, harmless.
    #          comment_ratio z = -2 (few comments)   -> risk +2, bad.
    signs = np.array([{"high": 1.0, "low": -1.0}.get(directions.get(f, ""), 0.0) for f in features])
    return np.where(signs == 0, np.abs(X), X * signs)


def choose_k(
    X: np.ndarray, k_min: int, k_max: int, random_state: int
) -> tuple[int, dict[int, float]]:
    """Pick the K-Means cluster count with the best silhouette score.

    The silhouette score measures how cleanly the groups separate (closer to 1 =
    each function sits clearly in its own group). We try each k and keep the best.

    Returns:
        The chosen k and the silhouette score for every k tried. Falls back to
        k=1 (no scores) when there are too few distinct points to compare.
    """
    n_distinct = len(np.unique(X, axis=0))
    upper = min(k_max, n_distinct - 1)
    scores: dict[int, float] = {}
    for k in range(k_min, upper + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)
        scores[k] = float(silhouette_score(
            X, labels, sample_size=min(len(X), SILHOUETTE_SAMPLE), random_state=random_state
        ))
    if not scores:
        return 1, scores
    return max(scores, key=scores.__getitem__), scores


def detect_anomalies(df: pd.DataFrame, settings: DetectionSettings) -> DetectionResult:
    """Run Isolation Forest, PCA and K-Means over function metrics.

    Functions below ``min_sloc`` source lines (stubs, one-liners) and rows
    missing any feature value (functions radon could not tokenize) are left
    out; both are counted in the summary.

    ``is_outlier`` is the raw Isolation Forest verdict (unusual in any direction).
    ``is_anomaly`` additionally requires a risky deviation: some feature at least
    ``min_risk_z`` standard deviations off in its risk direction (``risk_z``).
    ``top_driver`` is the feature with the largest risky deviation.

    Raises:
        ValueError: If fewer than two usable rows remain.
    """
    # Drop incomplete rows and tiny functions.
    data = add_derived_features(df)
    complete = data.dropna(subset=settings.features)
    usable = complete[complete["sloc"] >= settings.min_sloc].reset_index(drop=True)
    n_dropped = len(data) - len(complete)
    n_small = len(complete) - len(usable)
    if len(usable) < 2:
        raise ValueError(f"Need at least 2 functions with complete metrics, got {len(usable)}")

    X = build_feature_matrix(usable, settings)

    # Isolation Forest: rare points are isolated in fewer random splits. scikit-learn
    # returns lower scores for outliers, so negate: higher anomaly_score = more unusual.
    forest = IsolationForest(
        n_estimators=settings.n_estimators,
        contamination=settings.contamination,
        random_state=settings.random_state,
    ).fit(X)
    usable["anomaly_score"] = -forest.score_samples(X)
    usable["is_outlier"] = forest.predict(X) == -1

    # Flag an outlier only if some metric is at least min_risk_z standard deviations
    # worse than average.
    risk = risk_deviation(X, settings.features, settings.risk_directions)
    driver_idx = risk.argmax(axis=1)
    usable["risk_z"] = risk.max(axis=1).round(2)
    usable["is_anomaly"] = usable["is_outlier"] & (usable["risk_z"] >= settings.min_risk_z)
    usable["top_driver"] = [settings.features[i] for i in driver_idx]
    usable["top_driver_z"] = X[np.arange(len(X)), driver_idx].round(2)

    # PCA: 2-D projection for the dashboard map.
    n_components = min(settings.pca_components, X.shape[1], len(X))
    pca = PCA(n_components=n_components, random_state=settings.random_state)
    projected = pca.fit_transform(X)
    for i in range(n_components):
        usable[f"pc{i + 1}"] = projected[:, i]

    # K-Means: group functions with similar metric profiles.
    k, silhouettes = choose_k(X, settings.k_min, settings.k_max, settings.random_state)
    if k == 1:
        usable["cluster"] = 0
    else:
        usable["cluster"] = KMeans(
            n_clusters=k, n_init=10, random_state=settings.random_state
        ).fit_predict(X)

    usable = usable.sort_values("anomaly_score", ascending=False).reset_index(drop=True)

    cluster_profiles = (
        usable.groupby("cluster")
        .agg(
            size=("name", "size"),
            anomaly_rate=("is_anomaly", "mean"),
            **{f"median_{f}": (f, "median") for f in settings.features},
        )
        .round(3)
        .reset_index()
        .to_dict(orient="records")
    )
    summary: dict[str, Any] = {
        "n_functions": len(usable),
        "n_dropped_incomplete": n_dropped,
        "n_excluded_small": n_small,
        "min_sloc": settings.min_sloc,
        "n_outliers": int(usable["is_outlier"].sum()),
        "n_anomalies": int(usable["is_anomaly"].sum()),
        "risk_directions": settings.risk_directions,
        "min_risk_z": settings.min_risk_z,
        "features": settings.features,
        "log_features": settings.log_features,
        "isolation_forest": {
            "contamination": settings.contamination,
            "n_estimators": settings.n_estimators,
        },
        "pca": {
            "n_components": n_components,
            "explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
            "loadings": {
                f"pc{i + 1}": dict(zip(settings.features, comp.round(4).tolist()))
                for i, comp in enumerate(pca.components_)
            },
        },
        "kmeans": {
            "k": k,
            "silhouette_by_k": {str(kk): round(s, 4) for kk, s in silhouettes.items()},
            "clusters": cluster_profiles,
        },
    }
    return DetectionResult(functions=usable, summary=summary)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Detect anomalous functions from code metrics.")
    parser.add_argument(
        "--input", type=Path, default=None,
        help="function_metrics.csv to read (default: <processed_data>/function_metrics.csv).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Where to write results (default: paths.processed_data from config).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    config = load_config(args.config)
    processed_dir = PROJECT_ROOT / config["paths"]["processed_data"]

    input_path: Path = args.input or processed_dir / "function_metrics.csv"
    if not input_path.is_file():
        logger.error("Input not found: %s (run extract_metrics.py first)", input_path)
        return 1

    settings = DetectionSettings.from_config(config.get("anomaly_detection", {}))
    try:
        result = detect_anomalies(pd.read_csv(input_path), settings)
    except ValueError as e:
        logger.error("%s", e)
        return 1

    output_dir: Path = args.output_dir or processed_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    result.functions.to_csv(output_dir / "function_anomalies.csv", index=False)
    with (output_dir / "anomaly_summary.json").open("w", encoding="utf-8") as f:
        json.dump(result.summary, f, indent=2)

    s = result.summary
    logger.info(
        "Scored %d functions: %d anomalies, %d clusters (PCA variance explained: %s) -> %s",
        s["n_functions"], s["n_anomalies"], s["kmeans"]["k"],
        s["pca"]["explained_variance_ratio"], output_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
