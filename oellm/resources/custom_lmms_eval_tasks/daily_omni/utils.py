"""Custom lmms-eval task utilities for Daily-Omni (arXiv:2505.17862).

Daily-Omni evaluates synchronous audio-visual reasoning across 1,197 multiple-choice
questions over 684 real-world videos (30s and 60s) from ``liarliar/Daily-Omni``.
"""

from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

eval_logger = logging.getLogger("lmms-eval")

_CACHE_SUBDIR = "Daily-Omni"
_VALID_CHOICES = ("A", "B", "C", "D")

_PROMPT_HEADER = (
    "Carefully watch this video and listen to its audio. "
    "Select the best answer to the following multiple-choice question based on the video and audio. "
    "Respond with only the letter (A, B, C, or D) of the correct option.\n"
)


def _resolve_cache_dir() -> Path:
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))
    return Path(hf_home) / _CACHE_SUBDIR


def _find_video_path(video_id: str, cache_dir: Path | None = None) -> Path:
    base = cache_dir if cache_dir is not None else _resolve_cache_dir()
    candidates = [
        base / "Videos" / video_id / f"{video_id}_video.mp4",
        base / video_id / f"{video_id}_video.mp4",
        base / "Videos" / f"{video_id}.mp4",
        base / f"{video_id}.mp4",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Daily-Omni video for video_id={video_id!r} not found under {base}. "
        f"Checked: {', '.join(str(c) for c in candidates)}"
    )


def daily_omni_doc_to_visual(doc: dict[str, Any]) -> list[str]:
    """Return the local path to the video file (which carries both video and audio)."""
    video_id = str(doc["video_id"]).strip()
    return [str(_find_video_path(video_id))]


def daily_omni_doc_to_text(
    doc: dict[str, Any], lmms_eval_specific_kwargs: dict[str, Any] | None = None
) -> str:
    """Format the Daily-Omni multiple-choice prompt."""
    choices = doc.get("Choice") or []
    lines = [_PROMPT_HEADER, str(doc["Question"]).strip()]
    for choice in choices:
        lines.append(str(choice).strip())
    return "\n".join(lines)


def _strip_choice_prefix(choice: str) -> str:
    return re.sub(r"^\s*[\(\[]?[A-Da-d][\)\]\.:]?\s*", "", choice).strip()


def extract_choice(response: str, choices: list[str] | None = None) -> str:
    """Extract a single MCQ option letter (A/B/C/D) from a model response.

    Returns ``""`` when no valid option can be parsed (never guesses a default).
    """
    text = (response or "").strip()
    if not text:
        return ""

    # 1. Bare letter or leading option marker: "B", "(B)", "B.", "B)", "**B**"
    lead = re.match(
        r"^\s*(?:\*\*|__)?[\(\[]?\s*([A-Da-d])\s*[\)\]]?(?:\*\*|__)?(?:\s*[\.\:\-]\s*|$)",
        text,
    )
    if lead:
        return lead.group(1).upper()

    # 2. Explicit answer phrasing: "The answer is B", "Option: (C)", "Answer: D"
    explicit = re.findall(
        r"(?:answer|option|choice)\s*(?:is|:|=)\s*(?:\*\*|__)?[\(\[]?\s*([A-Da-d])\s*[\)\]]?(?:\*\*|__)?\b",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()

    # 3. Parenthesized/bracketed letter anywhere, e.g. "(C)"
    bracketed = re.findall(r"[\(\[]\s*([A-Da-d])\s*[\)\]]", text)
    if bracketed:
        return bracketed[-1].upper()

    # 4. Standalone uppercase option letter token (last occurrence)
    standalone = re.findall(r"\b([A-D])\b", text)
    if standalone:
        return standalone[-1]

    # 5. Fallback: unique match against option text
    if choices:
        lower_text = text.lower()
        matched = []
        for idx, raw_choice in enumerate(choices[: len(_VALID_CHOICES)]):
            body = _strip_choice_prefix(str(raw_choice))
            if body and body.lower() in lower_text:
                matched.append(_VALID_CHOICES[idx])
        if len(matched) == 1:
            return matched[0]

    return ""


def daily_omni_process_results(
    doc: dict[str, Any], results: list[str]
) -> dict[str, dict[str, Any]]:
    """Score one Daily-Omni prediction."""
    raw_pred = results[0] if results else ""
    choices = doc.get("Choice") or []
    pred = extract_choice(raw_pred, choices)
    gt = str(doc.get("Answer", "")).strip().upper()
    score = 1.0 if (pred and pred == gt) else 0.0
    return {
        "daily_omni_acc": {
            "score": score,
            "pred": pred,
            "gt": gt,
            "type": str(doc.get("Type", "")),
            "duration": str(doc.get("video_duration", "")),
        }
    }


def daily_omni_aggregate_results(results: list[dict[str, Any]]) -> float:
    """Aggregate overall accuracy (0–1) and log per-category / per-duration breakdowns."""
    if not results:
        return 0.0

    by_type: dict[str, list[float]] = defaultdict(list)
    by_duration: dict[str, list[float]] = defaultdict(list)
    scores: list[float] = []

    for item in results:
        s = float(item.get("score", 0.0))
        scores.append(s)
        if item.get("type"):
            by_type[item["type"]].append(s)
        if item.get("duration"):
            by_duration[item["duration"]].append(s)

    overall = sum(scores) / len(scores)
    eval_logger.info("Daily-Omni overall accuracy: %.4f (n=%d)", overall, len(scores))
    for cat in sorted(by_type):
        vals = by_type[cat]
        eval_logger.info(
            "  Daily-Omni [%s]: %.4f (n=%d)", cat, sum(vals) / len(vals), len(vals)
        )
    for dur in sorted(by_duration):
        vals = by_duration[dur]
        eval_logger.info(
            "  Daily-Omni [%s]: %.4f (n=%d)", dur, sum(vals) / len(vals), len(vals)
        )
    return overall
