"""Parsing and scoring for BoundingDocs: ANLS on the answer, IoU on its box.

Boxes are ``(x0, y0, x1, y1)`` on the page's 0-1000 scale, top-left origin.
The dataset stores an answer's word boxes as ``[width, height, x, y]`` (the
dataset card's "bottom left" wording is wrong; the boxes match Textract's
top-left geometry) and the model is asked for ``[x, y, w, h]``; both are
converted here.

Two conventions are reported:

- every question counts, and a missing answer or box scores 0 (``anls``,
  ``mean_iou``, ...): the platform's headline numbers;
- only *valid* predictions count, those with a non-empty ``content`` and a
  four-number ``position`` (``anls_valid``, ``mean_iou_valid``, ...): the
  convention of the reference implementation, which skips the rest. Read
  them with ``valid_rate``.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from statistics import mean

Box = tuple[float, float, float, float]

_FENCED = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_TRAILING_COMMA_OBJECT = re.compile(r",\s*}")
_TRAILING_COMMA_ARRAY = re.compile(r",\s*\]")


def parse_prediction(raw: str) -> dict | None:
    """The JSON object in a model's reply, or None.

    Accepts a fenced ```json block or the outermost ``{...}`` of the reply,
    and forgives trailing commas, like the reference parsers.
    """
    text = raw.strip()
    fenced = _FENCED.search(text)
    if fenced:
        text = fenced.group(1).strip()
    match = _OBJECT.search(text)
    if not match:
        return None
    candidate = _TRAILING_COMMA_OBJECT.sub("}", match.group(0))
    candidate = _TRAILING_COMMA_ARRAY.sub("]", candidate)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def xywh_to_xyxy(position: object) -> Box | None:
    """A predicted ``[x, y, w, h]`` as a box, or None if it is not four numbers."""
    if not isinstance(position, list | tuple) or len(position) != 4:
        return None
    if not all(_is_number(v) for v in position):
        return None
    x, y, w, h = (float(v) for v in position)
    return (x, y, x + w, y + h)


def union_box(locations: Sequence[Sequence[float]]) -> Box:
    """The box enclosing an answer's word boxes, given as ``[w, h, x, y]``."""
    if not locations:
        raise ValueError("an answer needs at least one word box")
    boxes = [(x, y, x + w, y + h) for w, h, x, y in locations]
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: Box, b: Box) -> float:
    inter = _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def center_distance(a: Box, b: Box) -> float:
    """Distance between centres over the diagonal of the box enclosing both."""
    distance = math.dist(
        ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    )
    diagonal = math.dist(
        (min(a[0], b[0]), min(a[1], b[1])), (max(a[2], b[2]), max(a[3], b[3]))
    )
    return distance / diagonal if diagonal > 0 else 0.0


def anls(ground_truth: str, prediction: object) -> float:
    """ANLS* (Peer et al. 2024) with its default threshold of 0.5."""
    from anls_star import anls_score

    return float(anls_score(ground_truth, prediction))


def score_prediction(raw: str, answer: str, gt_box: Box) -> dict:
    """Score one reply against the question's first answer and its box."""
    parsed = parse_prediction(raw)
    content = parsed.get("content") if parsed else None
    box = xywh_to_xyxy(parsed.get("position")) if parsed else None
    has_content = content is not None and content != "" and content != []
    record: dict = {
        "parsed": parsed is not None,
        "valid": bool(content) and box is not None,
        "anls": anls(answer, content) if has_content else 0.0,
        "iou": iou(box, gt_box) if box else 0.0,
        "center_distance": center_distance(box, gt_box) if box else None,
        "content": content,
        "box": list(box) if box else None,
    }
    return record


def source_slug(source: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")


def _rate(values: Sequence[float], threshold: float) -> float:
    return sum(v >= threshold for v in values) / len(values)


def aggregate(records: list[dict]) -> dict[str, float | int]:
    """Reduce per-question records (with a ``source`` key) to the reported metrics."""
    if not records:
        raise RuntimeError("BoundingDocs evaluation produced no samples")

    ious = [r["iou"] for r in records]
    metrics: dict[str, float | int] = {
        "anls": mean(r["anls"] for r in records),
        "mean_iou": mean(ious),
        "iou_50": _rate(ious, 0.5),
        "iou_75": _rate(ious, 0.75),
        "json_rate": mean(r["parsed"] for r in records),
        "valid_rate": mean(r["valid"] for r in records),
    }

    valid = [r for r in records if r["valid"]]
    if valid:
        valid_ious = [r["iou"] for r in valid]
        metrics["anls_valid"] = mean(r["anls"] for r in valid)
        metrics["mean_iou_valid"] = mean(valid_ious)
        metrics["iou_50_valid"] = _rate(valid_ious, 0.5)
        metrics["iou_75_valid"] = _rate(valid_ious, 0.75)
        metrics["center_distance_valid"] = mean(r["center_distance"] for r in valid)

    per_source: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        per_source[r["source"]].append(r)
    for source, rows in sorted(per_source.items()):
        slug = source_slug(source)
        metrics[f"anls_{slug}"] = mean(r["anls"] for r in rows)
        metrics[f"mean_iou_{slug}"] = mean(r["iou"] for r in rows)
    metrics["macro_anls"] = mean(
        mean(r["anls"] for r in rows) for rows in per_source.values()
    )
    metrics["macro_mean_iou"] = mean(
        mean(r["iou"] for r in rows) for rows in per_source.values()
    )

    metrics["n_questions"] = len(records)
    metrics["n_valid"] = len(valid)
    metrics["n_sources"] = len(per_source)
    return metrics
