"""Streamlit dashboard: explore anomaly results, search code, get AI refactoring advice.

In plain words: Streamlit turns this Python script into a web page. Every time
you click something, Streamlit re-runs the script from top to bottom and redraws
the page; the @st.cache_resource functions remember slow things (loaded data,
the AI model) so they aren't reloaded on every click.

Layout: main() at the bottom builds the page -> sidebar() + four tabs
(overview_tab, map_tab, explorer_tab, search_tab). The "Ask Claude" button lives
in recommendation_section().

Usage:
    streamlit run app.py
Set ANOMALY_AI_CONFIG to use a config file other than configs/config.yaml.
"""

# בעברית: הדשבורד - אתר שמציג את התוצאות ומאפשר לשאול את Claude.
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.analysis_store import AnalysisStore, AnalysisUnavailableError
from src.build_rag import CHROMA_SUBDIR, DEFAULT_COLLECTION
from src.config import PROJECT_ROOT, load_config
from src.context_builder import (
    ContextSettings,
    FunctionNotFoundError,
    function_details,
    refactoring_context,
)
from src.rag_retrieval import CodeSearcher, VectorStoreUnavailableError
from src.recommender import RecommendationError, RecommenderSettings, stream_recommendation

# טוען את מפתח ה-API מהקובץ .env
load_dotenv(PROJECT_ROOT / ".env")

# צבעים לגרפים (מצב בהיר וכהה)
# Reference palette slots 1-2 (blue, orange), validated all-pairs in both modes.
SERIES = {
    "light": {"Normal": "#2a78d6", "Flagged": "#eb6834"},
    "dark": {"Normal": "#3987e5", "Flagged": "#d95926"},
}
# Label ink (text-secondary tokens): values never wear the series color.
TEXT_SECONDARY = {"light": "#52514e", "dark": "#c3c2b7"}
FLAG_LABEL = "⚠ Flagged"
# הוראות שמוצגות אם עוד לא הריצו את הניתוח
PIPELINE_HINT = """\
```bash
python src/extract_metrics.py --path <repo_path>
python src/detect_anomalies.py
python src/build_rag.py --source <repo_path>
```"""


# --- Data loading -----------------------------------------------------------

# טעינת נתונים; נשמרים בזיכרון כדי לא לטעון בכל לחיצה
@st.cache_resource
def _load_config(path: str | None) -> dict[str, Any]:
    return load_config(Path(path) if path else None)


def get_config() -> dict[str, Any]:
    return _load_config(os.environ.get("ANOMALY_AI_CONFIG"))


def processed_dir() -> Path:
    return PROJECT_ROOT / get_config()["paths"]["processed_data"]


@st.cache_resource
def _load_analysis(path: str, mtime: float) -> AnalysisStore:  # mtime busts the cache
    return AnalysisStore.load(Path(path))


# תוצאות ה-ML; נטענות מחדש אם הקבצים השתנו
def get_analysis() -> AnalysisStore:
    """Anomaly results, reloaded automatically when the files change."""
    path = processed_dir()
    return _load_analysis(str(path), AnalysisStore.results_mtime(path))


@st.cache_resource
def _load_searcher(store_path: str, collection: str, model: str | None) -> CodeSearcher | None:
    try:
        return CodeSearcher(Path(store_path), collection, model)
    except VectorStoreUnavailableError:
        return None


# אינדקס החיפוש, או None אם עוד לא נבנה
def get_searcher() -> CodeSearcher | None:
    """Code index, or None if it has not been built."""
    config = get_config()
    rag = config.get("rag", {})
    return _load_searcher(
        str(PROJECT_ROOT / config["paths"]["vector_store"] / CHROMA_SUBDIR),
        rag.get("collection", DEFAULT_COLLECTION),
        rag.get("embedding_model"),
    )


# מצב בהיר או כהה (לבחירת צבעים)
def theme_mode() -> str:
    theme = getattr(st.context, "theme", None)
    return "dark" if getattr(theme, "type", "light") == "dark" else "light"


# טקסט תצוגה לפונקציה: שם · קובץ:שורה
def fn_label(row: pd.Series | dict[str, Any]) -> str:
    return f"{row['qualname']}  ·  {row['file']}:{row['lineno']}"


# --- Charts -----------------------------------------------------------------

# גרף עמודות: כמה פונקציות חריגות בכל קובץ
def hotspot_chart(hotspots: list[dict[str, Any]]) -> alt.Chart:
    """Horizontal bars: flagged functions per file (single series, direct labels)."""
    df = pd.DataFrame(hotspots)
    mode = theme_mode()
    color = SERIES[mode]["Normal"]
    base = alt.Chart(df).encode(
        y=alt.Y("file:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("n_anomalies:Q", title="Flagged functions", axis=alt.Axis(tickMinStep=1)),
        tooltip=[
            alt.Tooltip("file:N", title="File"),
            alt.Tooltip("n_anomalies:Q", title="Flagged"),
            alt.Tooltip("n_functions:Q", title="Functions scored"),
            alt.Tooltip("max_complexity:Q", title="Max complexity"),
        ],
    )
    bars = base.mark_bar(color=color, cornerRadiusEnd=4, size=14)
    labels = base.mark_text(align="left", dx=4, color=TEXT_SECONDARY[mode]).encode(text="n_anomalies:Q")
    return (bars + labels).properties(height=max(120, 26 * len(df)))


# "מפה": כל נקודה היא פונקציה, החריגות בכתום
def anomaly_map(df: pd.DataFrame) -> alt.Chart:
    """PCA scatter, flagged functions in orange diamonds (color + shape)."""
    palette = SERIES[theme_mode()]
    data = df.assign(status=df["is_anomaly"].map({True: "Flagged", False: "Normal"}))
    return (
        alt.Chart(data)
        .mark_point(filled=True, opacity=0.8, stroke=None)
        .encode(
            x=alt.X("pc1:Q", title="PC1 (mostly size & complexity)"),
            y=alt.Y("pc2:Q", title="PC2"),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["Normal", "Flagged"],
                                range=[palette["Normal"], palette["Flagged"]]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            shape=alt.Shape(
                "status:N",
                scale=alt.Scale(domain=["Normal", "Flagged"], range=["circle", "diamond"]),
                legend=None,
            ),
            size=alt.condition("datum.status == 'Flagged'", alt.value(110), alt.value(60)),
            order=alt.condition("datum.status == 'Flagged'", alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("qualname:N", title="Function"),
                alt.Tooltip("file:N", title="File"),
                alt.Tooltip("complexity:Q", title="Complexity"),
                alt.Tooltip("sloc:Q", title="Source lines"),
                alt.Tooltip("comment_ratio:Q", title="Comment ratio", format=".0%"),
                alt.Tooltip("anomaly_score:Q", title="Anomaly score", format=".3f"),
                alt.Tooltip("cluster:N", title="Cluster"),
            ],
        )
        .properties(height=460)
        .interactive()
    )


# --- Tabs -------------------------------------------------------------------

# לשונית "סקירה": מספרים כלליים, קבצים בעייתיים וקבוצות
def overview_tab(analysis: AnalysisStore) -> None:
    ov = analysis.overview(top_files=15)
    flagged = analysis.functions[analysis.functions["is_anomaly"]]
    cols = st.columns(4)
    cols[0].metric("Functions scored", f"{ov['n_functions_scored']:,}")
    cols[1].metric("Flagged", f"{ov['n_anomalies']:,}",
                   help="Unusual AND worse than typical (more complex, longer, or fewer comments).")
    cols[2].metric("Files with flags", f"{flagged['file'].nunique():,}")
    cols[3].metric("Skipped as tiny", f"{ov['n_excluded_small']:,}",
                   help=f"Functions under {ov['min_sloc']} source lines are not scored.")

    st.subheader("Hotspot files")
    if ov["hotspot_files"]:
        st.altair_chart(hotspot_chart(ov["hotspot_files"]), use_container_width=True)
    else:
        st.success("No flagged functions.")

    left, right = st.columns(2)
    with left:
        st.subheader("Why functions were flagged")
        drivers = pd.Series(ov["anomalies_by_driver"], name="Flagged functions")
        st.dataframe(
            drivers.rename_axis("Main reason").reset_index(),
            hide_index=True, use_container_width=True,
        )
    with right:
        st.subheader("Function groups (K-Means)")
        clusters = pd.DataFrame(ov["clusters"]).rename(columns={
            "cluster": "Group", "size": "Functions", "anomaly_rate": "Flagged share",
            "median_complexity": "Median complexity", "median_sloc": "Median lines",
            "median_comment_ratio": "Median comment ratio",
        })
        st.dataframe(
            clusters, hide_index=True, use_container_width=True,
            column_config={
                "Flagged share": st.column_config.NumberColumn(format="percent"),
                "Median comment ratio": st.column_config.NumberColumn(format="percent"),
            },
        )


# לשונית "מפה": גרף הפיזור של PCA
def map_tab(analysis: AnalysisStore) -> None:
    st.caption(
        "Each dot is a function, placed by PCA so similar metric profiles sit together. "
        "Flagged functions are orange diamonds. Hover for details; scroll to zoom."
    )
    st.altair_chart(anomaly_map(analysis.functions), use_container_width=True)
    with st.expander("Table view"):
        st.dataframe(
            analysis.functions[["qualname", "file", "lineno", "complexity", "sloc",
                                "comment_ratio", "anomaly_score", "is_anomaly", "pc1", "pc2"]],
            hide_index=True, use_container_width=True,
        )


# לשונית "סייר": טבלה עם סינון; לחיצה על שורה מציגה פרטים
def explorer_tab(analysis: AnalysisStore, searcher: CodeSearcher | None) -> None:
    df = analysis.functions
    f1, f2, f3 = st.columns([1, 2, 1])
    only_flagged = f1.toggle("Only flagged", value=True)
    file_choice = f2.selectbox("File", ["All files", *sorted(df["file"].unique())])
    driver_choice = f3.selectbox("Main reason", ["Any", *analysis.summary["features"]])

    view = df[df["is_anomaly"]] if only_flagged else df
    if file_choice != "All files":
        view = view[view["file"] == file_choice]
    if driver_choice != "Any":
        view = view[view["top_driver"] == driver_choice]
    view = view.sort_values("anomaly_score", ascending=False).reset_index(drop=True)

    if view.empty:
        st.info("No functions match these filters.")
        return

    table = view[["qualname", "file", "lineno", "complexity", "sloc", "comment_ratio",
                  "top_driver", "anomaly_score"]].copy()
    table.insert(0, "status", view["is_anomaly"].map({True: FLAG_LABEL, False: ""}))
    event = st.dataframe(
        table, hide_index=True, use_container_width=True, height=300,
        on_select="rerun", selection_mode="single-row",
        column_config={
            "status": st.column_config.TextColumn("", width="small"),
            "qualname": "Function", "file": "File", "lineno": "Line",
            "complexity": "Complexity", "sloc": "Lines",
            "comment_ratio": st.column_config.NumberColumn("Comments", format="percent"),
            "top_driver": "Main reason",
            "anomaly_score": st.column_config.NumberColumn("Score", format="%.3f"),
        },
    )
    # איזו שורה נבחרה? אם אף אחת - מציגים את הראשונה
    rows = event.selection.rows if event and event.selection else []
    row = view.iloc[rows[0] if rows else 0]
    if not rows:
        st.caption("Click a row to inspect it. Showing the top match.")
    function_panel(analysis, searcher, row["file"], int(row["lineno"]))


# פאנל לפונקציה אחת: מדדים, קוד, דוגמאות והמלצה
def function_panel(
    analysis: AnalysisStore, searcher: CodeSearcher | None, file: str, lineno: int
) -> None:
    try:
        if searcher is not None:
            limits = ContextSettings.from_config(get_config())
            ctx = refactoring_context(
                analysis, searcher, file, lineno,
                n_examples=limits.n_examples,
                max_source_lines=limits.source_max_lines,
                example_max_lines=limits.example_max_lines,
            )
        else:
            ctx = function_details(analysis, None, file, lineno, None)
    except FunctionNotFoundError as e:
        st.error(str(e))
        return

    st.divider()
    status = FLAG_LABEL if ctx["is_anomaly"] else "Not flagged"
    st.subheader(f"`{ctx['qualname']}`")
    st.caption(f"{ctx['file']} · lines {ctx['lineno']}–{ctx['endline']} · {status}")

    # ארבעה מדדים, כל אחד עם "גבוה מ-X% מהפונקציות"
    pct = ctx["percentiles"]
    m = st.columns(4)
    m[0].metric("Complexity", ctx["complexity"],
                help="Cyclomatic complexity: number of independent paths through the code.")
    m[0].caption(f"Higher than {pct['complexity']:.0f}% of functions")
    m[1].metric("Source lines", ctx["sloc"])
    m[1].caption(f"Longer than {pct['sloc']:.0f}% of functions")
    m[2].metric("Comment ratio", f"{ctx['comment_ratio']:.0%}")
    m[2].caption(f"More commented than {pct['comment_ratio']:.0f}% of functions")
    m[3].metric("Anomaly score", f"{ctx['anomaly_score']:.3f}")
    m[3].caption(f"Main reason: {ctx['top_driver']}")

    if searcher is None:
        st.warning("Code index not built, so source and similar functions are unavailable.\n\n"
                   + PIPELINE_HINT)
        return

    with st.expander("Source code", expanded=True):
        if ctx.get("source"):
            with st.container(height=420):  # long functions scroll instead of pushing the page
                st.code(ctx["source"], language="python", line_numbers=True)
            if ctx.get("source_truncated"):
                st.caption(f"Showing the first lines of {ctx['source_total_lines']}.")
        else:
            st.caption("Source not found in the code index (rebuild it?).")

    examples = ctx.get("healthy_similar_functions") or []
    if examples:
        st.markdown("**Similar functions that were not flagged** (in-repo examples to follow)")
        for ex in examples:
            stats = ex["anomaly"] or {}
            with st.expander(f"{ex['qualname']} · {ex['file']}:{ex['lineno']} · "
                             f"complexity {stats.get('complexity')} · similarity {ex['similarity']:.2f}"):
                st.code(ex.get("source", ""), language="python")

    recommendation_section(ctx)


# כפתור "Ask Claude" והצגת ההמלצה בזמן אמת
def recommendation_section(ctx: dict[str, Any]) -> None:
    # Answers are remembered per function for this browser session, so clicking
    # elsewhere doesn't throw away (or pay again for) a recommendation.
    st.markdown("#### AI refactoring recommendation")
    settings = RecommenderSettings.from_config(get_config().get("recommender", {}))
    key = f"rec::{ctx['file']}::{ctx['lineno']}"
    cache: dict[str, str] = st.session_state.setdefault("recommendations", {})

    if key in cache:
        st.markdown(cache[key])
        if not st.button("Regenerate", key=f"regen-{key}"):
            return
        del cache[key]
    elif not st.button(f"Ask Claude ({settings.model})", key=f"ask-{key}", type="primary"):
        st.caption("Sends this function's metrics, source and examples to the Claude API.")
        return

    try:
        # התשובה מופיעה על המסך תוך כדי כתיבה
        text = st.write_stream(stream_recommendation(ctx, settings))
    except RecommendationError as e:
        st.error(str(e))
        return
    cache[key] = text if isinstance(text, str) else "".join(map(str, text))


# לשונית "חיפוש": חיפוש קוד לפי תיאור במילים
def search_tab(analysis: AnalysisStore, searcher: CodeSearcher | None) -> None:
    if searcher is None:
        st.warning("Code index not built yet.\n\n" + PIPELINE_HINT)
        return
    query = st.text_input("Describe what the code does",
                          placeholder="e.g. validate the input array has no missing values")
    k = st.slider("Results", 3, 20, 8)
    if not query:
        return
    with st.spinner("Searching (first search loads the embedding model)..."):
        hits = searcher.search(query, k=k)
    for hit in hits:
        status = analysis.status(hit.file, hit.lineno)
        badge = f" · {FLAG_LABEL}" if status and status["is_anomaly"] else ""
        with st.expander(f"{hit.score:.2f} · {hit.qualname} · {hit.file}:{hit.lineno}{badge}"):
            st.code(hit.source, language="python", line_numbers=True)


# --- Page -------------------------------------------------------------------

# סרגל צד: מצב הנתונים והאם יש מפתח API
def sidebar(analysis: AnalysisStore | None, searcher: CodeSearcher | None) -> None:
    with st.sidebar:
        st.header("Data")
        if searcher is not None:
            info = searcher.info
            st.caption(f"**Repository:** `{info.get('source', '?')}`")
            st.caption(f"**Indexed:** {info.get('built_at', '?')} · {searcher.count():,} functions")
        else:
            st.caption("Code index: not built")
        if analysis is not None:
            st.caption(f"**Anomaly results:** {analysis.summary['n_functions']:,} functions scored")
        if st.button("Reload data"):
            st.cache_resource.clear()
            st.rerun()
        st.header("Claude API")
        has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
        st.caption("✔ API key found" if has_key else
                   "No ANTHROPIC_API_KEY set. Add it to `.env` to enable AI recommendations.")


# בונה את העמוד: כותרת, סרגל צד וארבע לשוניות
def main() -> None:
    st.set_page_config(page_title="Code Anomaly Analysis", page_icon="🔍", layout="wide")
    st.title("Code Anomaly Analysis")

    searcher = get_searcher()
    try:
        analysis = get_analysis()
    except AnalysisUnavailableError:
        sidebar(None, searcher)
        st.info("No analysis results yet. Run the pipeline on a repository first:\n\n" + PIPELINE_HINT)
        return
    sidebar(analysis, searcher)

    overview, amap, explorer, search = st.tabs(
        ["Overview", "Anomaly map", "Function explorer", "Code search"]
    )
    with overview:
        overview_tab(analysis)
    with amap:
        map_tab(analysis)
    with explorer:
        explorer_tab(analysis, searcher)
    with search:
        search_tab(analysis, searcher)


# Streamlit מריץ את הקובץ מההתחלה בכל לחיצה
main()
