"""Local override for lmms-eval's ``worldsense_w_subtitle`` task.

Upstream ``lmms_eval.tasks.worldsense.utils.load_subtitles`` calls
``section.split("\\n")`` without stripping leading blank lines, which crashes
with ``ValueError: not enough values to unpack`` on WorldSense ``.srt`` files
that contain empty subtitle cues (roughly half the dataset).

This override fixes ``load_subtitles`` (using ``section.strip().split("\\n")``
and skipping blank/malformed cues) and delegates everything else to upstream
``lmms_eval.tasks.worldsense.utils``.
"""

from __future__ import annotations

import os
from typing import Any


def parse_subtitle_time(time_str: str) -> float:
    h, m, s_ms = time_str.strip().split(":")
    s, ms = s_ms.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def load_subtitles(subtitle_path: str) -> dict[tuple[float, float], str]:
    """Parse an SRT file tolerating blank subtitle cues and leading newlines."""
    subtitles: dict[tuple[float, float], str] = {}
    with open(os.path.expanduser(subtitle_path), encoding="utf-8") as file:
        content = file.read().replace("\r\n", "\n").split("\n\n")
        for section in content:
            stripped = section.strip()
            if not stripped:
                continue
            lines = stripped.split("\n")
            if len(lines) < 3 or " --> " not in lines[1]:
                continue
            time_range = lines[1].split(" --> ")
            start_time = parse_subtitle_time(time_range[0])
            end_time = parse_subtitle_time(time_range[1])
            text = " ".join(line for line in lines[2:])
            subtitles[(start_time, end_time)] = text
    return subtitles


def _upstream():
    from lmms_eval.tasks.worldsense import utils as ws_utils

    ws_utils.load_subtitles = load_subtitles
    return ws_utils


def worldsense_doc_to_visual(doc: dict[str, Any]):
    return _upstream().worldsense_doc_to_visual(doc)


def worldsense_doc_to_text_subtitle(
    doc: dict[str, Any], lmms_eval_specific_kwargs: dict[str, Any] | None = None
):
    return _upstream().worldsense_doc_to_text_subtitle(doc, lmms_eval_specific_kwargs)


def worldsense_process_results(doc: dict[str, Any], results: list[str]):
    return _upstream().worldsense_process_results(doc, results)


def worldsense_aggregate_results(results: list[Any]):
    return _upstream().worldsense_aggregate_results(results)
