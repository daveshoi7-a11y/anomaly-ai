"""Tests for src/recommender.py with a fake Anthropic client (no network)."""

# בעברית: בדיקות להמלצות של Claude, עם לקוח מזויף (בלי אינטרנט).
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from src.recommender import (
    RecommendationError,
    RecommenderSettings,
    build_user_message,
    stream_recommendation,
)

CONTEXT: dict[str, Any] = {
    "file": "pkg/engine.py", "qualname": "Engine.run", "lineno": 10, "endline": 90,
    "complexity": 40, "sloc": 70, "loc": 80, "comment_ratio": 0.05, "anomaly_score": 0.7,
    "risk_z": 3.2, "top_driver": "complexity", "top_driver_z": 3.2,
    "percentiles": {"complexity": 99.0, "sloc": 97.0, "comment_ratio": 10.0},
    "cluster_profile": {"cluster": 1},
    "source": "def run(self):\n    pass", "source_truncated": True, "source_total_lines": 81,
    "healthy_similar_functions": [{
        "file": "pkg/small.py", "qualname": "helper", "lineno": 1, "similarity": 0.8,
        "anomaly": {"complexity": 3, "sloc": 9}, "source": "def helper():\n    return 1",
    }],
}


# תשובה מזויפת שמגיעה בחלקים
class FakeStream:
    def __init__(self, chunks: list[str], stop_reason: str) -> None:
        self.text_stream = iter(chunks)
        self._final = SimpleNamespace(stop_reason=stop_reason)

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get_final_message(self) -> SimpleNamespace:
        return self._final


# לקוח Claude מזויף שזוכר מה נשלח אליו
class FakeClient:
    def __init__(self, chunks: list[str] | None = None, stop_reason: str = "end_turn",
                 error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []

        def stream(**kwargs: Any) -> FakeStream:
            self.calls.append(kwargs)
            if error:
                raise error
            return FakeStream(chunks or [], stop_reason)

        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=stream))


# ההודעה ל-Claude כוללת מדדים, קוד ודוגמאות
def test_user_message_contains_metrics_source_and_examples() -> None:
    msg = build_user_message(CONTEXT)
    assert "`Engine.run` in `pkg/engine.py`" in msg
    assert '"complexity": 99.0' in msg
    assert "truncated: first lines of 81" in msg
    assert "def helper()" in msg


# התשובה מגיעה בחלקים עם ההגדרות הנכונות
def test_streams_text_with_settings_and_fallbacks() -> None:
    client = FakeClient(["## Why", " it was flagged"])
    settings = RecommenderSettings(model="claude-opus-5-5", effort="low", max_tokens=500)
    text = "".join(stream_recommendation(CONTEXT, settings, client))  # type: ignore[arg-type]
    assert text == "## Why it was flagged"
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["max_tokens"] == 500
    assert call["output_config"] == {"effort": "low"}
    assert call["extra_body"] == {"fallbacks": "default"}
    assert call["betas"] == ["server-side-fallback-2026-07-01"]


# סירוב של Claude = שגיאה ברורה
def test_refusal_raises() -> None:
    client = FakeClient(["partial"], stop_reason="refusal")
    with pytest.raises(RecommendationError, match="declined"):
        list(stream_recommendation(CONTEXT, client=client))  # type: ignore[arg-type]


# תשובה שנחתכה מקבלת הערה
def test_max_tokens_appends_note() -> None:
    client = FakeClient(["text"], stop_reason="max_tokens")
    out = "".join(stream_recommendation(CONTEXT, client=client))  # type: ignore[arg-type]
    assert "cut off" in out


# מפתח API שגוי: הודעה ידידותית
def test_auth_error_becomes_friendly_message() -> None:
    response = httpx2.Response(401, request=httpx2.Request("POST", "https://api.anthropic.com"))
    error = anthropic.AuthenticationError("bad key", response=response, body=None)
    with pytest.raises(RecommendationError, match="ANTHROPIC_API_KEY"):
        list(stream_recommendation(CONTEXT, client=FakeClient(error=error)))  # type: ignore[arg-type]


# ההגדרות נקראות מ-config.yaml
def test_settings_from_config() -> None:
    s = RecommenderSettings.from_config({"effort": "medium"})
    assert (s.model, s.effort, s.max_tokens) == ("claude-opus-5-5", "medium", 16000)
