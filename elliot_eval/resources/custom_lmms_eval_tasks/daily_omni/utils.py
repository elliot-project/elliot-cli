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


def _find_audio_path(video_id: str, cache_dir: Path | None = None) -> Path:
    base = cache_dir if cache_dir is not None else _resolve_cache_dir()
    candidates = [
        base / "Videos" / video_id / f"{video_id}_audio.wav",
        base / video_id / f"{video_id}_audio.wav",
        base / "Videos" / f"{video_id}.wav",
        base / f"{video_id}.wav",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Daily-Omni audio for video_id={video_id!r} not found under {base}. "
        f"Checked: {', '.join(str(c) for c in candidates)}"
    )


def daily_omni_doc_to_visual(doc: dict[str, Any]) -> list[str]:
    """Return local paths to both the video (.mp4) and separate audio (.wav) files.

    Chat-style omni wrappers in lmms-eval (``qwen2_5_omni``, ``qwen3_omni``) set
    ``use_audio_in_video=False`` and expect audio as a separate content block, so
    returning ``[video_path, audio_path]`` ensures models receive both modalities.
    """
    video_id = str(doc["video_id"]).strip()
    return [str(_find_video_path(video_id)), str(_find_audio_path(video_id))]


def daily_omni_doc_to_text(
    doc: dict[str, Any], lmms_eval_specific_kwargs: dict[str, Any] | None = None
) -> str:
    """Format the official Daily-Omni multiple-choice prompt."""
    question = str(doc["Question"]).strip()
    choices = doc.get("Choice") or []
    return (
        "Your task is to accurately answer multiple-choice questions based on the given video and audio together.\n"
        "Select the single most accurate answer from the given choices.\n"
        f"Question: {question}\n"
        f"Choices: {choices}\n"
        "Your answer should be a capital letter representing your choice: A, B, C, or D. "
        "Don't generate any other text."
    )


def extract_choice(response: str) -> str:
    """Extract a single MCQ option letter (A/B/C/D) using the official Daily-Omni parser.

    Matches ``extract_choice_letter`` from ``Lliar-liar/Daily-Omni``: checks whether
    the first non-whitespace character is in ``A/B/C/D``; otherwise returns the first
    standalone uppercase ``A/B/C/D`` token. Returns ``""`` when no valid option can
    be parsed.
    """
    if not response or not isinstance(response, str):
        return ""
    text = response.strip()
    if not text:
        return ""

    if text[0] in _VALID_CHOICES:
        return text[0]

    first_standalone = re.search(r"\b([ABCD])\b", text)
    if first_standalone:
        return first_standalone.group(1)

    return ""


def daily_omni_process_results(
    doc: dict[str, Any], results: list[str]
) -> dict[str, dict[str, Any]]:
    """Score one Daily-Omni prediction."""
    raw_pred = results[0] if results else ""
    pred = extract_choice(raw_pred)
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
