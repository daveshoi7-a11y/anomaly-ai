"""Run the whole analysis on one repository: metrics -> anomaly detection -> code index.

In plain words: the "one button" that runs the three steps in order, the same
way you would run them by hand. analyze.bat calls this.

Writes to the configured ``data/`` directories, which the dashboard and the MCP
server read.

Usage:
    python src/pipeline.py --path <repo_path> [--skip-index] [--config <yaml>]
"""

# בעברית: "כפתור אחד" שמריץ את שלושת השלבים לפי הסדר.
import argparse
import logging
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import build_rag, detect_anomalies, extract_metrics

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Analyze a repository end to end.")
    parser.add_argument("--path", type=Path, required=True, help="Repository to analyze.")
    parser.add_argument(
        "--skip-index", action="store_true",
        help="Skip building the code search index (the slowest step).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path.")
    return parser.parse_args(argv)


# נקודת הכניסה: מריץ מדידה -> זיהוי חריגות -> אינדקס
def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Stops at the first failing step; returns its exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    if not args.path.is_dir():
        logger.error("Not a directory: %s", args.path)
        return 1

    config_args = ["--config", str(args.config)] if args.config else []
    # רשימת השלבים: מדידה וזיהוי חריגות
    steps = [
        ("Measuring functions", extract_metrics.main, ["--path", str(args.path), *config_args]),
        ("Detecting anomalies", detect_anomalies.main, config_args),
    ]
    # בניית האינדקס איטית, אפשר לדלג עליה
    if not args.skip_index:
        steps.append(("Building code index", build_rag.main, ["--source", str(args.path), *config_args]))

    # מריצים כל שלב; אם אחד נכשל - עוצרים
    for i, (label, step, step_args) in enumerate(steps, start=1):
        logger.info("[%d/%d] %s...", i, len(steps), label)
        started = time.monotonic()
        code = step(step_args)
        if code != 0:
            logger.error("Step failed: %s", label)
            return code
        logger.info("[%d/%d] done in %.0f s", i, len(steps), time.monotonic() - started)

    logger.info("Analysis complete. Open the dashboard with `streamlit run app.py`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
