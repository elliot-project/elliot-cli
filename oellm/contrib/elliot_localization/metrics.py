"""Scoring, as in the evaluator's ``score.py`` for the protocols wired here.

The function bodies are copied from the source repository (see
``_vendor/__init__.py`` for the commit) and must stay identical to it:

- ``gui_point``, ``gui_accuracy``, ``referring_accuracy``, ``diagnostics``,
  ``primary_metric``: ``evaluator/score.py``
- ``IOU_SWEEP``, ``om_summary`` (``_om_summary``) and the Rex-Omni branch of
  ``score``: ``evals_localization/eval.py``

``score_group`` follows ``evaluator/score.py::score_group`` for the box
protocol on datasets that are not scored with FastEvaluate (COCO and LVIS
boxes are, and are not wired in this suite yet).
"""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

IOU_SWEEP = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
FASTEVAL_DATASETS = {"COCO", "LVIS", "LVIS_fullval"}


def gui_point(target):
    """Convert a predicted point or box to one click point."""
    if len(target) == 2:
        return target
    if len(target) == 4:
        return [(target[0] + target[2]) / 2, (target[1] + target[3]) / 2]
    raise ValueError(f"Unsupported GUI target with {len(target)} coordinates")


def gui_accuracy(rows):
    """Measure whether any predicted center falls inside the target UI box."""
    correct = 0
    by_type = defaultdict(lambda: [0, 0])
    by_source = defaultdict(lambda: [0, 0])
    for row in rows:
        gt_box = next(iter(row["gt"].values()))[0]
        x1, y1, x2, y2 = gt_box
        targets = [target for values in row["predictions"].values() for target in values]
        hit = any(
            x1 <= gui_point(target)[0] <= x2 and y1 <= gui_point(target)[1] <= y2
            for target in targets
        )
        correct += hit
        data_type = row.get("data_type", "unknown") or "unknown"
        data_source = row.get("data_source", "unknown") or "unknown"
        by_type[data_type][0] += hit
        by_type[data_type][1] += 1
        by_source[data_source][0] += hit
        by_source[data_source][1] += 1
    return {
        "accuracy": correct / len(rows),
        "n": len(rows),
        "by_type": {key: value[0] / value[1] for key, value in sorted(by_type.items())},
        "by_source": {
            key: value[0] / value[1] for key, value in sorted(by_source.items())
        },
    }


def referring_accuracy(rows):
    """First predicted box accuracy at IoU >= 0.5 for single-target referring."""
    correct = 0
    for row in rows:
        targets = [box for boxes in row["gt"].values() for box in boxes]
        if len(targets) != 1:
            raise ValueError("Referring accuracy requires exactly one ground-truth box")
        predictions = [box for boxes in row["predictions"].values() for box in boxes]
        if not predictions or row["status"] == "error":
            continue
        a, b = predictions[0], targets[0]
        # A point is not a box: keep this query in the denominator as a miss.
        # Do not skip to a later prediction, since this metric uses the first.
        if len(a) != 4:
            continue
        intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )
        union = (
            max(0, a[2] - a[0]) * max(0, a[3] - a[1])
            + max(0, b[2] - b[0]) * max(0, b[3] - b[1])
            - intersection
        )
        correct += union > 0 and intersection / union >= 0.5
    return correct / len(rows)


def diagnostics(rows):
    """Summarize output coverage and spatial target counts."""
    return {
        "samples": len(rows),
        "invalid_target_dimensions": sum(
            len(target)
            not in (
                {2, 4}
                if row["benchmark_protocol"] == "gui"
                else {2}
                if row["benchmark_protocol"] == "point"
                else {4}
            )
            for row in rows
            for targets in row["predictions"].values()
            for target in targets
        ),
        "errors": sum(row["status"] == "error" for row in rows),
        "nonempty_predictions": sum(bool(row["predictions"]) for row in rows),
        "predicted_targets": sum(
            len(values) for row in rows for values in row["predictions"].values()
        ),
        "ground_truth_targets": sum(
            len(values) for row in rows for values in row["gt"].values()
        ),
    }


def primary_metric(protocol, metrics):
    """Choose the headline metric appropriate to one protocol."""
    if "mAP" in metrics:
        return metrics["mAP"]
    if "accuracy" in metrics:
        return metrics["accuracy"]
    if "Acc@IoU0.5" in metrics:
        return metrics["Acc@IoU0.5"]
    if protocol == "gui":
        return metrics["accuracy"]
    if protocol == "point":
        return metrics["F1@0.5"]
    return metrics["F1@mean"]


def om_summary(res):
    out = {}
    for iou, blk in sorted(res.items(), key=lambda kv: float(kv[0])):
        m = blk["basic_metrics"][next(iter(blk["basic_metrics"]))]
        p = sum(m["precisions"]) / len(m["precisions"])
        r = sum(m["recalls"]) / len(m["recalls"])
        out[f"F1@{iou}"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    out["F1@mean"] = sum(out.values()) / len(out)
    return out


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def rex_score(answers_path: Path):
    """``eval.score`` for a dataset that is neither sspro nor a FastEvaluate box set."""
    from oellm.contrib.elliot_localization._vendor import other_metric as om

    entries = _read_jsonl(answers_path)
    ds, task = entries[0]["dataset_name"], entries[0].get("task_name")
    if ds == "sspro" or (
        ds in FASTEVAL_DATASETS and task not in ("pointing", "pointing_referring")
    ):
        raise NotImplementedError(f"{ds} is not scored by this suite yet")
    ious = [0.5] if task in ("pointing", "pointing_referring") else IOU_SWEEP
    return om_summary(
        om.UniversalMetricsCalculator().calculate_all_metrics(entries, ious)
    )


def score_group(rows, output_dir: Path):
    """Score one dataset under one protocol, as ``score.py::score_group`` does."""
    protocol = rows[0]["benchmark_protocol"]
    dataset = rows[0]["benchmark_dataset"]
    spec = rows[0].get("evaluation") or {}
    if spec.get("metric"):
        raise NotImplementedError(f"{protocol}/{dataset} is not scored by this suite yet")
    if protocol == "gui":
        return gui_accuracy(rows)
    if protocol != "box":
        raise NotImplementedError(f"{protocol}/{dataset} is not scored by this suite yet")
    path = output_dir / f"{protocol}__{dataset}.answer.jsonl"
    _write_jsonl(path, rows)
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        metrics = rex_score(path)
    if protocol == "box" and dataset.startswith("RefCOCO"):
        metrics["Acc@IoU0.5"] = referring_accuracy(rows)
    return metrics


def score(rows, output_dir: Path) -> dict:
    """``scores.json`` content for one dataset, in the evaluator's own layout."""
    protocol = rows[0]["benchmark_protocol"]
    dataset = rows[0]["benchmark_dataset"]
    metrics = score_group(rows, output_dir)
    return {
        "samples": len(rows),
        "datasets": {
            f"{protocol}/{dataset}": {
                "family": rows[0]["benchmark_family"],
                "primary_metric": primary_metric(protocol, metrics),
                "metrics": metrics,
                "diagnostics": diagnostics(rows),
            }
        },
    }
