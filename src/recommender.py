"""Refactoring recommendations from Claude, grounded in the refactoring context.

In plain words: we package up everything we know about one flagged function
(its numbers, its code, and a few healthier look-alikes from the same project),
send it to Claude with instructions on what kind of review to write, and pass
Claude's answer back piece by piece as it is written ("streaming"), so the
dashboard can show it appearing live instead of waiting for the whole text.

Takes the dict built by :func:`src.context_builder.refactoring_context` and
streams back a Markdown refactoring plan. Credentials come from the usual
Anthropic sources (``ANTHROPIC_API_KEY`` / ``.env``, or an ``ant auth login``
profile).
"""

# בעברית: שולח פונקציה חריגה ל-Claude ומקבל המלצת שיפור.
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import anthropic

# המודל של Claude, והגדרת גיבוי למקרה של סירוב
DEFAULT_MODEL: str = "claude-opus-5-5"
FALLBACK_BETA: str = "server-side-fallback-2026-07-01"

# ההוראות ל-Claude: מה לכתוב ובאיזה מבנה
# The standing instructions for Claude: its role and the exact sections to write.
SYSTEM_PROMPT: str = """\
You are a senior software engineer reviewing one function that an anomaly
detector flagged as a refactoring candidate. You receive its metrics (with
percentile ranks against every other function in the same repository), its
source, and a few similar functions from the same repository that were NOT
flagged.

Write a concise Markdown review with these sections:
## Why it was flagged
Two or three sentences grounded in the numbers given.
## Recommended refactoring
Concrete steps: name the helpers to extract or the structure to introduce and
say which lines/responsibilities move where. Reuse patterns from the healthy
similar functions when they genuinely fit, and say which one you are following.
## Expected result
Rough complexity/size of each resulting piece.
## Risks and tests
Behaviour that could change, callers to check, tests to add.

Only use what the provided source shows; if the source is truncated, say what
you could not see instead of guessing. Do not rewrite the whole function.
"""


# שגיאה ברורה אם לא התקבלה המלצה
class RecommendationError(RuntimeError):
    """The recommendation could not be produced (credentials, API error, refusal)."""


# הגדרות: איזה מודל, כמה "לחשוב", אורך תשובה
@dataclass
class RecommenderSettings:
    """Mirrors the ``recommender`` config section."""

    model: str = DEFAULT_MODEL
    effort: str = "high"
    max_tokens: int = 16000

    @classmethod
    def from_config(cls, section: dict[str, Any]) -> "RecommenderSettings":
        return cls(
            model=section.get("model", DEFAULT_MODEL),
            effort=section.get("effort", "high"),
            max_tokens=section.get("max_tokens", 16000),
        )


# בונה את ההודעה ל-Claude: מדדים, קוד ודוגמאות
def build_user_message(context: dict[str, Any]) -> str:
    """Render the refactoring context as the user turn.

    This is the "briefing" Claude reads: metrics as JSON, then the source code,
    then the healthy similar functions it can use as examples.
    """
    metrics = {
        k: context.get(k)
        for k in ["complexity", "sloc", "loc", "comment_ratio", "anomaly_score",
                  "risk_z", "top_driver", "top_driver_z", "percentiles", "cluster_profile"]
    }
    parts = [
        f"Function: `{context['qualname']}` in `{context['file']}` "
        f"(lines {context['lineno']}-{context['endline']})",
        "### Metrics\n```json\n" + json.dumps(metrics, indent=2) + "\n```",
    ]
    truncated = context.get("source_truncated")
    note = f" (truncated: first lines of {context.get('source_total_lines')})" if truncated else ""
    parts.append(f"### Source{note}\n```python\n{context.get('source') or '(source unavailable)'}\n```")

    # דוגמאות לפונקציות דומות ו"בריאות"
    examples = context.get("healthy_similar_functions") or []
    if examples:
        parts.append("### Similar functions that were not flagged")
        for ex in examples:
            stats = ex.get("anomaly") or {}
            parts.append(
                f"`{ex['qualname']}` in `{ex['file']}` "
                f"(complexity {stats.get('complexity')}, sloc {stats.get('sloc')}, "
                f"similarity {ex.get('similarity')})\n```python\n{ex.get('source', '')}\n```"
            )
    return "\n\n".join(parts)


# שולח ל-Claude ומחזיר את התשובה חלק אחרי חלק
def stream_recommendation(
    context: dict[str, Any],
    settings: RecommenderSettings | None = None,
    client: anthropic.Anthropic | None = None,
) -> Iterator[str]:
    """Yield the recommendation text as it streams in.

    Uses server-side refusal fallbacks (``fallbacks: "default"``) so a declined
    request is retried on Anthropic's recommended fallback model.

    Raises:
        RecommendationError: On missing credentials, API errors, or a refusal.
    """
    settings = settings or RecommenderSettings()
    try:
        # Anthropic() finds the API key by itself (ANTHROPIC_API_KEY from .env).
        client = client or anthropic.Anthropic()
        # effort = how hard Claude thinks (low..max). fallbacks="default" means: if
        # this model declines, Anthropic automatically retries on a backup model.
        with client.beta.messages.stream(
            model=settings.model,
            max_tokens=settings.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_message(context)}],
            output_config={"effort": settings.effort},
            betas=[FALLBACK_BETA],
            extra_body={"fallbacks": "default"},
        ) as stream:
            yield from stream.text_stream  # hand each new piece of text to the caller
            final = stream.get_final_message()
    # Turn technical API errors into messages a person can act on.
    except anthropic.AuthenticationError as e:
        raise RecommendationError(
            "Claude rejected the credentials. Set ANTHROPIC_API_KEY in .env (or run `ant auth login`)."
        ) from e
    except anthropic.RateLimitError as e:
        raise RecommendationError("Rate limited by the Claude API; try again in a minute.") from e
    except anthropic.APIStatusError as e:
        raise RecommendationError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RecommendationError("Could not reach the Claude API (network error).") from e
    except anthropic.AnthropicError as e:  # e.g. no credentials configured at all
        raise RecommendationError(
            f"{e}. Set ANTHROPIC_API_KEY in .env (or run `ant auth login`)."
        ) from e

    # בודקים איך התשובה הסתיימה (סירוב או חיתוך)
    if final.stop_reason == "refusal":
        raise RecommendationError("Claude declined to review this function.")
    if final.stop_reason == "max_tokens":
        yield "\n\n*(Response cut off at the token limit.)*"
