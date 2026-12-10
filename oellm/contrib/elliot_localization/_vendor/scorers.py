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
