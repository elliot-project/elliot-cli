"""Parity: elliot-cli plugin vs the original elliot-localization-eval code (CPU only).

Run with the elliot-cli venv:
    uv run python scripts/elliot_localization_parity.py <loc-eval checkout> <dir with annotation files>

The annotation directory holds ``<dataset>.jsonl`` for every benchmark in
``benchmarks.py``, as downloaded from Rex-Omni-EvalData ``_annotations/box_eval/``.

The venv also needs the scorer's dependencies (numpy, pycocotools, shapely, tqdm).

Checks, on every query of every benchmark in ``benchmarks.py``:
  A. records the plugin builds == rows of the original 850 manifest (same source_row)
  B. prompts: plugin == original, for every prompt family
  C. parsing: plugin == original on synthetic model answers of many shapes
  D. the inference loop (run.py): identical prediction records with the same fake model
  E. scoring: identical scores.json numbers (Rex F1 sweep + Acc@IoU0.5 + diagnostics)
"""

import importlib
import json
import os
import random
import sys
import tempfile
import types
from argparse import Namespace
from pathlib import Path

LOC = Path(sys.argv[1]).resolve()
DATA = Path(sys.argv[2]).resolve()

# ---------------------------------------------------------------- original code
os.environ["EVAL_DATA"] = tempfile.mkdtemp()  # paths.py wants an existing EvalData dir
sys.modules["fastevaluate"] = types.ModuleType(
    "fastevaluate"
)  # C++ ext, unused on this path
for p in [
    LOC / "evaluator",
    LOC / "evals_localization",
    LOC / "evals_localization/vendor/rex_omni",
    LOC / "evals_localization/vendor/rex_omni/metrics",
    LOC / "evals_localization/vendor/rex_omni/utils",
    LOC / "evals_localization/vendor/embodied",
]:
    sys.path.insert(0, str(p))
orig_run = importlib.import_module("run")  # evaluator/run.py
orig_parse = importlib.import_module("localization_parsing")
orig_score = importlib.import_module("score")  # evaluator/score.py
orig_scorer = orig_score.common.load_scorer()  # evals_localization/eval.py

# ---------------------------------------------------------------- plugin code
from oellm.contrib.elliot_localization import data as p_data  # noqa: E402
from oellm.contrib.elliot_localization import metrics as p_metrics  # noqa: E402
from oellm.contrib.elliot_localization._vendor import localization_parsing as p_parse  # noqa: E402
from oellm.contrib.elliot_localization._vendor import run as p_run  # noqa: E402
from oellm.contrib.elliot_localization.benchmarks import BENCHMARKS  # noqa: E402

assert orig_run is not p_run and orig_parse is not p_parse

failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


# ---------------------------------------------------------------- A. records
records = {}
for task, b in BENCHMARKS.items():
    records[task] = p_data.build_records(
        b, DATA / f"{b.dataset}.jsonl", Path("/EvalData")
    )
manifest = [json.loads(line) for line in open(LOC / "manifests/benchmark_850_v4.jsonl")]
manifest = [
    r
    for r in manifest
    if r["benchmark_protocol"] == "box"
    and r["dataset_name"] in {b.dataset for b in BENCHMARKS.values()}
]
by_id = {r["sample_id"]: r for recs in records.values() for r in recs}
diffs = 0
for m in manifest:
    mine = by_id[m["sample_id"]]
    for k, v in m.items():
        if k in ("selection_stratum", "image_file"):
            continue
        diffs += mine.get(k) != v
    diffs += (
        Path(mine["image_file"]).relative_to("/EvalData").as_posix()
        != Path(m["image_file"]).as_posix().split("EvalData/", 1)[1]
    )
check(
    "A records == 850-manifest rows",
    diffs == 0,
    f"{len(manifest)} manifest rows, {diffs} field differences",
)
all_records = [r for recs in records.values() for r in recs]
print(
    f"      {len(all_records)} queries in {len(records)} benchmarks; manifest rows per "
    f"dataset: { {d: sum(m['dataset_name'] == d for m in manifest) for d in sorted({m['dataset_name'] for m in manifest})} }"
)

# ---------------------------------------------------------------- B. prompts
families = [
    ("qwen", None),
    ("elliot", None),
    ("rex-omni", None),
    ("elliot-loc", None),
    ("elliot-loc", "mixed_special_xyxy_grouped_all_instances_v2"),
]
mismatch = 0
for rec in all_records:
    for fam, fmt in families:
        mismatch += p_run.prompt_for(rec, fam, fmt) != orig_run.prompt_for(rec, fam, fmt)
check(
    "B prompts identical",
    mismatch == 0,
    f"{len(all_records) * len(families)} prompts, {mismatch} differ",
)
print("      example qwen prompt:", p_run.prompt_for(all_records[0], "qwen"))

# ---------------------------------------------------------------- C. parsing
rng = random.Random(0)


def synthetic_answer(rec):
    boxes = [(label, b) for label, bs in rec["gt"].items() for b in bs]
    if len(boxes) != 1:
        return synthetic_multi_answer(rec, boxes)
    box = boxes[0][1]
    w = max(box[2], 1) * rng.uniform(1.0, 1.8)
    h = max(box[3], 1) * rng.uniform(1.0, 1.8)
    q = [
        round(v / s * 1000 + rng.gauss(0, 30))
        for v, s in zip(box, (w, h, w, h), strict=True)
    ]
    label = next(iter(rec["gt"]))
    shapes = [
        f'```json\n[{{"bbox_2d": [{q[0]}, {q[1]}, {q[2]}, {q[3]}], "label": "{label}"}}]\n```',
        f"[{q[0]}, {q[1]}, {q[2]}, {q[3]}]",
        f"<think>the box is roughly 1, 2</think>({q[2]}, {q[3]}, {q[0]}, {q[1]})",
        f"bbox: [{q[0] / 1000:.3f}, {q[1] / 1000:.3f}, {q[2] / 1000:.3f}, {q[3] / 1000:.3f}]",
        f"[{q[0]}, {q[1]}, {q[2] + 900}, {q[3] + 900}] and [1, 2, 3, 4]",
        "I cannot find it.",
        f"{q[0]} {q[1]} {q[2]} {q[3]}",
        "",
    ]
    return rng.choice(shapes), w, h


def synthetic_multi_answer(rec, boxes):
    """Detection-style answers: several boxes, labelled or not, in several formats."""
    w = max([b[2] for _, b in boxes] + [1]) * rng.uniform(1.0, 1.5)
    h = max([b[3] for _, b in boxes] + [1]) * rng.uniform(1.0, 1.5)
    kept = rng.sample(boxes, k=min(len(boxes), rng.randint(0, 12)))
    q = [
        (
            label,
            [
                round(v / s * 1000 + rng.gauss(0, 20))
                for v, s in zip(b, (w, h, w, h), strict=True)
            ],
        )
        for label, b in kept
    ]
    shapes = [
        "\n".join(f"{label}: [{c[0]}, {c[1]}, {c[2]}, {c[3]}]" for label, c in q),
        json.dumps([{"bbox_2d": c, "label": label} for label, c in q]),
        "[" + ", ".join(f"[{c[0]}, {c[1]}, {c[2]}, {c[3]}]" for _, c in q) + "]",
        "<think>scanning</think>"
        + "\n".join(f"- {label} ({c[2]}, {c[3]}, {c[0]}, {c[1]})" for label, c in q),
        "",
    ]
    return rng.choice(shapes), w, h


answers = {r["sample_id"]: synthetic_answer(r) for r in all_records}
mismatch = 0
for rec in all_records:
    raw, w, h = answers[rec["sample_id"]]
    for fam in ("qwen", "elliot", "elliot-loc"):
        a = orig_parse._parse(raw.split("</think>")[-1], rec, fam, w, h)
        b = p_parse._parse(raw.split("</think>")[-1], rec, fam, w, h)
        mismatch += a != b
check(
    "C parsing identical",
    mismatch == 0,
    f"{len(all_records) * 3} answers, {mismatch} differ",
)


# ---------------------------------------------------------------- D. run.py loop
def fake_adapter_module(parse):
    def create_adapter(config):
        def predict_batch(records, prompts, max_new_tokens):
            out = []
            for rec in records:
                if rec["source_row"] % 997 == 5:
                    raise RuntimeError("simulated batch failure")
                raw, w, h = answers[rec["sample_id"]]
                out.append(
                    {
                        "raw_response": raw,
                        "predictions": parse(
                            raw.split("</think>")[-1], rec, config["family"], w, h
                        ),
                        "hit_token_cap": len(raw) > 60,
                        "generated_tokens": len(raw),
                    }
                )
            return out

        return {"name": config["name"], "predict_batch": predict_batch}

    mod = types.ModuleType("fake")
    mod.create_adapter = create_adapter
    return mod


sys.modules["fake_orig_adapter"] = fake_adapter_module(orig_parse._parse)
sys.modules["fake_plugin_adapter"] = fake_adapter_module(p_parse._parse)
orig_run.ADAPTER_MODULES["fake"] = "fake_orig_adapter"
p_run.ADAPTER_MODULES["fake"] = "fake_plugin_adapter"

tmp = Path(tempfile.mkdtemp())
config = {"name": "fake-qwen", "family": "qwen"}
outputs = {}
for side, module in (("orig", orig_run), ("plugin", p_run)):
    d = tmp / side
    d.mkdir()
    (d / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_records))
    (d / "config.json").write_text(json.dumps(config))
    module.run(
        Namespace(
            manifest=d / "manifest.jsonl",
            output=d / "pred.jsonl",
            adapter="fake",
            adapter_config=d / "config.json",
            prompt_family="qwen",
            batch_size=64,
            max_new_tokens=4096,
            retry_max_new_tokens=0,
            shard_index=0,
            num_shards=1,
            limit=0,
            fail_fast=False,
            expected_manifest_sha256=None,
            expected_group_count=None,
        )
    )
    outputs[side] = [json.loads(line) for line in open(d / "pred.jsonl")]
same = outputs["orig"] == outputs["plugin"]
errors = sum(r["status"] == "error" for r in outputs["plugin"])
check(
    "D inference-loop records identical",
    same,
    f"{len(outputs['plugin'])} records, {errors} simulated per-sample errors on both sides",
)

# ---------------------------------------------------------------- E. scoring
for b in BENCHMARKS.values():
    ds = b.dataset
    rows = [r for r in outputs["plugin"] if r["benchmark_dataset"] == ds]
    od = tmp / f"orig_scores_{ds}"
    od.mkdir()
    o_metrics = orig_score.score_group(
        [dict(r) for r in rows], Path(os.environ["EVAL_DATA"]), od, orig_scorer
    )
    o = {
        "primary": orig_score.primary_metric("box", o_metrics),
        "metrics": o_metrics,
        "diagnostics": orig_score.diagnostics(rows),
    }
    pd = tmp / f"plugin_scores_{ds}"
    pd.mkdir()
    (group,) = p_metrics.score([dict(r) for r in rows], pd)["datasets"].values()
    p = {
        "primary": group["primary_metric"],
        "metrics": group["metrics"],
        "diagnostics": group["diagnostics"],
    }
    check(
        f"E scores identical ({ds})",
        o == p,
        f"{b.metric}={p['metrics'][b.metric]:.6f}  F1@mean={p['metrics']['F1@mean']:.6f}  n={len(rows)}",
    )

print("\nALL PARITY CHECKS PASSED" if not failures else f"\nFAILED: {failures}")
sys.exit(1 if failures else 0)
