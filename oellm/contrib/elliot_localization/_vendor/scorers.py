"""The scorers a benchmark names for its boxes, points or GUI clicks.

Each is called with all rows of one benchmark and protocol, and returns a dict
of metrics; a benchmark that names several gets their metrics together.

    rex_f1              Rex-Omni F1 (vendored other_metric): boxes over IoU
                        0.50:0.95, points by landing inside an instance mask
    official_ap(gt)     official COCO/LVIS AP via FastEvaluate, against the
                        ground-truth file gt (relative to the EvalData root)
    accuracy_at_iou05   share of questions whose first box has IoU >= 0.5 with
                        the single target (kinds/referring.py)
    gui_hit_rate        share of questions whose click lands inside the element's
                        box (kinds/gui.py)
    fixed_confidence_ap COCO AP (pycocotools) with every detection's confidence
                        fixed at 1, against the rows' own ground-truth file
    mask_hit_accuracy   per answer, the share of its points inside the target
                        region's mask; mean over answers
"""
import contextlib
import io
import json


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _vendored(rows, ctx, ground_truth):
    """Write the rows as an answer file and score it with the vendored scorers (eval.py)."""
    protocol = rows[0]["benchmark_protocol"]
    dataset = rows[0]["benchmark_dataset"]
    path = ctx.output_dir / f"{protocol}__{dataset}.answer.jsonl"
    _write_jsonl(path, rows)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return ctx.scorer.score(path, coco_gt=ground_truth)


def rex_f1(rows, ctx):
    return _vendored(rows, ctx, None)


class official_ap:
    """Official COCO/LVIS AP against one ground-truth file."""

    def __init__(self, ground_truth):
        self.ground_truth = ground_truth

    def path(self, eval_data):
        return eval_data / self.ground_truth if self.ground_truth else None

    def __call__(self, rows, ctx):
        return _vendored(rows, ctx, self.path(ctx.eval_data))


# kinds/ is imported when a scorer runs: benchmark files import this module while
# kinds/ is still loading, so a module-level import would be circular.

def accuracy_at_iou05(rows, ctx):
    from .kinds import referring
    return {"Acc@IoU0.5": referring.accuracy(rows)}


def gui_hit_rate(rows, ctx):
    from .kinds import gui
    return gui.accuracy(rows)


def mask_hit_accuracy(rows, ctx):
    """RefSpatial's official accuracy: per answer, the share of its points inside
    the region's mask; then the mean over answers."""
    from pycocotools import mask as mask_utils

    values = []
    for row in rows:
        masks = [mask for items in row["gt"].values() for mask in items]
        if len(masks) != 1:
            raise ValueError("RefSpatial requires exactly one valid-region mask")
        mask = mask_utils.decode(masks[0])
        points = [point for items in row["predictions"].values() for point in items]
        hits = 0
        if row["status"] != "error":
            for point in points:
                if len(point) != 2:
                    raise ValueError("RefSpatial predictions must be points")
                x, y = point
                if 0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]:
                    hits += int(mask[int(y), int(x)] != 0)
        values.append(hits / len(points) if points else 0.0)
    return {"accuracy": sum(values) / len(values), "n": len(values)}


def fixed_confidence_ap(rows, ctx):
    """COCO AP (pycocotools) against the rows' own ground-truth file
    (evaluation.coco_gt), with every detection's confidence fixed at 1."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    paths = {row["evaluation"]["coco_gt"] for row in rows}
    if len(paths) != 1:
        raise ValueError("Mixed ODinW ground truths")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(next(iter(paths)))
        names = {value["name"]: key for key, value in gt.cats.items()}
        predictions = []
        unknown = 0
        for row in rows:
            if row["status"] == "error":
                continue
            for label, boxes in row["predictions"].items():
                if label not in names:
                    unknown += len(boxes)
                    continue
                for box in boxes:
                    if len(box) != 4:
                        raise ValueError("ODinW predictions must be boxes")
                    x1, y1, x2, y2 = box
                    predictions.append({
                        "image_id": row["evaluation"]["image_id"],
                        "category_id": names[label],
                        "score": 1.0,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                    })
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt.dataset["images"],
                "categories": gt.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = [row["evaluation"]["image_id"] for row in rows]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {
        "mAP": float(evaluator.stats[0]),
        "AP50": float(evaluator.stats[1]),
        "AP75": float(evaluator.stats[2]),
        "unknown_label_targets": unknown,
    }
