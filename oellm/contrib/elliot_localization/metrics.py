"""Scoring, as in the evaluator's ``score.py`` for the protocols wired here.

The function bodies are copied from the source repository (see
``_vendor/__init__.py`` for the commit) and must stay identical to it:

- ``gui_point``, ``gui_accuracy``, ``referring_accuracy``, ``diagnostics``,
  ``primary_metric``: ``evaluator/score.py``
- ``IOU_SWEEP``, ``om_summary`` (``_om_summary``) and the Rex-Omni branch of
  ``score``: ``evals_localization/eval.py``

``score_group`` follows ``evaluator/score.py::score_group`` for the GUI and
point protocols and for the box protocol on datasets that are not scored with
FastEvaluate (COCO and LVIS boxes are, and are not wired in this suite yet).
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from oellm.contrib.elliot_localization._vendor import scorers
from oellm.contrib.elliot_localization._vendor.benchmarks import BENCHMARKS, benchmark_for
from oellm.contrib.elliot_localization._vendor.kinds import gui, referring

IOU_SWEEP = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
# Box scoring goes through FastEvaluate where the benchmark names official_ap.
FASTEVAL_DATASETS = {
    name
    for name, benchmark in BENCHMARKS.items()
    if benchmark.box
    and any(isinstance(s, scorers.official_ap) for s in benchmark.box.scorers)
}

gui_point = gui.click
gui_accuracy = gui.accuracy
referring_accuracy = referring.accuracy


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
    if protocol not in ("box", "point"):
        raise NotImplementedError(f"{protocol}/{dataset} is not scored by this suite yet")
    path = output_dir / f"{protocol}__{dataset}.answer.jsonl"
    _write_jsonl(path, rows)
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        metrics = rex_score(path)
    declared = benchmark_for(dataset).protocol(protocol)
    if declared and scorers.accuracy_at_iou05 in declared.scorers:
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
