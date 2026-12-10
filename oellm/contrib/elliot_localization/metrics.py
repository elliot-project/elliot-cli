"""Scoring, as in the evaluator's ``score.py`` for the protocols wired here.

``gui_point``, ``gui_accuracy`` and ``referring_accuracy`` are the vendored
evaluator's own (``_vendor/kinds/gui.py``, ``_vendor/kinds/referring.py``).
The other function bodies are copied from the source repository (see
``_vendor/__init__.py`` for the commit) and must stay identical to it:

- ``diagnostics``, ``primary_metric`` and the branches of ``score_group`` for
  rows that carry their own evaluation metric (RefCOCO/RefCOCO+, ODinW13,
  RefSpatialBench; their metrics are the vendored ``protocol_metrics.py``):
  ``evaluator/score.py``
- ``IOU_SWEEP``, ``om_summary`` (``_om_summary``), ``subset_gt``
  (``_subset_gt``), ``convert_to_fasteval_tsv``, ``fasteval_summary``
  (``_fasteval_summary``) and the FastEvaluate and Rex-Omni branches of
  ``score`` (here ``rex_score``): ``evals_localization/eval.py``

COCO and LVIS boxes are scored with the official AP by Rex-Omni's FastEvaluate
(``fastevaluate.py``) against the official ground truth; every other box and
point benchmark by Rex-Omni's ``other_metric``. Which datasets use FastEvaluate,
and which add Acc@IoU0.5, is read from the vendored benchmark files
(``_vendor/benchmarks/``).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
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


def subset_gt(entries, full_gt_json, out_path):
    # restrict official GT to the answered images + populated categories
    # (fastevaluate fills unpopulated categories with -1 sentinels -> poisoned means)
    gt = json.load(open(full_gt_json))
    files = {os.path.basename(a["image_path"]) for a in entries}
    # basename both sides, like their converter (LVIS file_names carry train2017/ prefixes)
    imgs = [i for i in gt["images"] if os.path.basename(i["file_name"]) in files]
    if len(imgs) == len(gt["images"]):
        return full_gt_json  # full run: use the pristine official file
    ids = {i["id"] for i in imgs}
    anns = [a for a in gt["annotations"] if a["image_id"] in ids]
    cats = {a["category_id"] for a in anns}
    json.dump(
        {
            "images": imgs,
            "annotations": anns,
            "categories": [c for c in gt["categories"] if c["id"] in cats],
        },
        open(out_path, "w"),
    )
    return out_path


def convert_to_fasteval_tsv(answers_path, coco_json, out_tsv):
    """answer.jsonl -> fastevaluate TSV. Same logic as the vendored converter's main()
    (positive_only mode), written out here for readability and using their helpers for
    the id maps."""
    from oellm.contrib.elliot_localization._vendor import (
        convert_coco_lvis_to_standard_format as convert_mod,
    )

    info = convert_mod.load_coco_categories(str(coco_json))
    name_to_id, id_to_name = info["name_to_id"], info["id_to_name"]
    image_path_to_id = convert_mod.build_image_path_to_id(info["data"])
    gt_cats = {}  # image_id -> category ids with GT
    for ann in info["data"]["annotations"]:
        gt_cats.setdefault(ann["image_id"], []).append(ann["category_id"])

    with open(out_tsv, "w", encoding="utf-8") as out:
        for a in _read_jsonl(answers_path):
            image_id = image_path_to_id[os.path.basename(a["image_path"])]
            entries = []
            for cat_name, boxes in a["extracted_predictions"].items():
                cat_key = str(cat_name).lower().replace("_", " ")
                if cat_key not in name_to_id:  # unknown label -> dropped, like theirs
                    continue
                cat_id = name_to_id[cat_key]
                # positive_only, exactly like theirs: only filters when the image HAS gt
                if image_id in gt_cats and cat_id not in gt_cats[image_id]:
                    continue
                for box in boxes:
                    if len(box) != 4:
                        continue
                    x1, y1, x2, y2 = box
                    entries.append(
                        {
                            "class": id_to_name[cat_id],
                            "conf": 0.2,
                            "rect": [x1, y1, x2 - x1, y2 - y1],
                        }
                    )
            out.write(f"{image_id}\t{json.dumps(entries, ensure_ascii=False)}\n")
    return out_tsv


def fasteval_summary(res):
    from oellm.contrib.elliot_localization._vendor import coco_lvis_metric as clm

    p, r = (
        clm.safe_mean(res["precision"]),
        clm.safe_mean(res["recall"]),
    )  # THEIR summary math
    p50, r50 = clm.safe_mean(res["precision50"]), clm.safe_mean(res["recall50"])
    p95, r95 = clm.safe_mean(res["precision95"]), clm.safe_mean(res["recall95"])
    return {
        "F1@0.5": clm.f1(p50, r50),
        "F1@0.95": clm.f1(p95, r95),
        "F1@mean": clm.f1(p, r),
    }


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def rex_score(answers_path: Path, coco_gt=None):
    """``eval.score`` for every dataset but sspro (GUI rows use ``gui_accuracy``)."""
    from oellm.contrib.elliot_localization._vendor import other_metric as om

    entries = _read_jsonl(answers_path)
    ds, task = entries[0]["dataset_name"], entries[0].get("task_name")
    if ds == "sspro":
        raise NotImplementedError("sspro rows are scored by gui_accuracy")
    if ds in FASTEVAL_DATASETS and task not in ("pointing", "pointing_referring"):
        from oellm.contrib.elliot_localization.fastevaluate import fastevaluate as fe

        assert coco_gt, f"{ds} box scoring needs the official GT json (coco_gt=...)"
        gt = subset_gt(entries, coco_gt, str(answers_path) + ".subset_gt.json")
        tsv = convert_to_fasteval_tsv(
            answers_path, gt, str(answers_path) + ".fast_eval.tsv"
        )
        res = fe.evaluate(str(gt), tsv, 0, 0, "lvis" if ds.startswith("LVIS") else "coco")
        return fasteval_summary(res)
    ious = [0.5] if task in ("pointing", "pointing_referring") else IOU_SWEEP
    return om_summary(
        om.UniversalMetricsCalculator().calculate_all_metrics(entries, ious)
    )


def score_group(rows, output_dir: Path, official_gt: Path | None = None):
    """Score one dataset under one protocol, as ``score.py::score_group`` does.

    ``official_gt`` is the COCO/LVIS ground-truth file of a FastEvaluate box
    benchmark (``official_gt_path``)."""
    protocol = rows[0]["benchmark_protocol"]
    dataset = rows[0]["benchmark_dataset"]
    spec = rows[0].get("evaluation") or {}
    if spec.get("metric") == "referring_accuracy":
        return {"Acc@IoU0.5": referring_accuracy(rows)}
    if spec.get("metric") in ("refspatial_accuracy", "coco_ap"):
        from oellm.contrib.elliot_localization._vendor.protocol_metrics import (
            odinw_metrics,
            refspatial_accuracy,
        )

        if any((r.get("evaluation") or {}).get("metric") != spec["metric"] for r in rows):
            raise ValueError("Mixed metric definitions within one dataset")
        return (
            refspatial_accuracy(rows)
            if spec["metric"] == "refspatial_accuracy"
            else odinw_metrics(rows)
        )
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
        metrics = rex_score(path, coco_gt=official_gt if protocol == "box" else None)
    declared = benchmark_for(dataset).protocol(protocol)
    if declared and scorers.accuracy_at_iou05 in declared.scorers:
        metrics["Acc@IoU0.5"] = referring_accuracy(rows)
    return metrics


def official_gt_path(dataset: str, protocol: str, roots) -> Path | None:
    """The ground-truth file the vendored benchmark names for official_ap for
    this protocol (relative to the EvalData root), found in the first of
    *roots* that has it; None where the protocol is scored without one."""
    declared = benchmark_for(dataset).protocol(protocol)
    for scorer in declared.scorers if declared else ():
        if isinstance(scorer, scorers.official_ap) and scorer.ground_truth:
            for root in roots:
                path = Path(root) / scorer.ground_truth
                if path.is_file():
                    return path
            raise FileNotFoundError(
                f"{dataset}: {scorer.ground_truth} not found under {list(map(str, roots))}"
            )
    return None


def score(rows, output_dir: Path, official_gt: Path | None = None) -> dict:
    """``scores.json`` content for one dataset, in the evaluator's own layout."""
    protocol = rows[0]["benchmark_protocol"]
    dataset = rows[0]["benchmark_dataset"]
    metrics = score_group(rows, output_dir, official_gt)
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
