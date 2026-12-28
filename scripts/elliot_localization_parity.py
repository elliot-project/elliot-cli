"""Parity: elliot-cli plugin vs the standalone Elliot localization evaluator (CPU only).

Run with the elliot-cli venv:
    uv run python scripts/elliot_localization_parity.py <loc-eval checkout> <data dir> [reference.jsonl ...]

``<data dir>`` holds one folder per source dataset, named after the repo with
``/`` replaced by ``__`` (``Mountchicken__Rex-Omni-EvalData``,
``OS-Copilot__ScreenSpot-v2``, ``jxu124__refcoco``, ``kcz358__ODinW-13``,
``BAAI__RefSpatial-Bench``, ...) and laid out as in the repo, with at least the
files of ``benchmarks.py`` (images are not needed, except RefSpatialBench's
masks and ODinW13's parquet, which holds its images). Optional
reference files are manifests the evaluator was run with; every one of their
rows for a benchmark in the table is compared with the rebuilt record.

The venv also needs the scorer's dependencies (numpy, pycocotools, shapely, tqdm).

COCO and LVIS boxes are scored with the official AP by FastEvaluate against the
official ground truth. With ``ELLIOT_LOC_EVALDATA_DIR`` set to an extracted
Rex-Omni EvalData directory (holding ``coco/instances_val2017.json`` and
``missing_annotaitons/lvis_v1_val_with_filename2.json``), both sides score them
with the FastEvaluate build of ``fastevaluate.py`` (setuptools and a C++
compiler needed); without it those two checks are reported as SKIP.
FastEvaluate is not deterministic on LVIS: on the same input, repeated
evaluations differ in the last digits of the strictest threshold (F1@0.95,
e.g. 0.035712 vs 0.035708; F1@0.5 and F1@mean identical), whichever code
calls it. Its 32 threads insert into shared std::maps through operator[],
which LVIS's 1,203 mostly absent categories reach. For COCO and LVIS the
check is therefore that the files FastEvaluate reads (answers, detection TSV
and subset ground truth) are byte-identical on both sides, and that the
scores then agree to 1e-4.

Checks, on every query of every benchmark in ``benchmarks.py``:
  A. records the plugin builds == rows of the original 850 manifest (same source_row),
     and == every row of the optional reference manifests
  B. prompts: plugin == original, for every prompt family
  C. parsing: plugin == original on synthetic model answers of many shapes
  D. the inference loop (run.py): identical prediction records with the same fake model
  E. scoring: identical scores.json numbers (Rex F1 sweep, official COCO/LVIS AP,
     Acc@IoU0.5, ODinW13 AP, RefSpatial accuracy, GUI accuracy, diagnostics)
"""

import atexit
import importlib
import json
import os
import random
import shutil
import sys
import tempfile
import types
from argparse import Namespace
from pathlib import Path

LOC = Path(sys.argv[1]).resolve()
DATA = Path(sys.argv[2]).resolve()

# ---------------------------------------------------------------- original code
# Every temporary folder lives under one root that is removed on exit (the
# inference-loop check alone writes several hundred MB).
TMP_ROOT = Path(tempfile.mkdtemp(prefix="elliot_loc_parity_"))
atexit.register(shutil.rmtree, TMP_ROOT, ignore_errors=True)
EVALDATA = os.environ.get("ELLIOT_LOC_EVALDATA_DIR", "").strip()
if EVALDATA:
    os.environ["EVAL_DATA"] = EVALDATA
    # The evaluator imports Rex-Omni's FastEvaluate as `fastevaluate`; both sides
    # use the same build of the same (hash-checked) sources.
    from oellm.contrib.elliot_localization.fastevaluate import fastevaluate as _fe

    sys.modules["fastevaluate"] = _fe
else:
    os.environ["EVAL_DATA"] = tempfile.mkdtemp(
        dir=TMP_ROOT
    )  # paths.py wants an existing EvalData dir
    sys.modules["fastevaluate"] = types.ModuleType(
        "fastevaluate"
    )  # C++ ext, unused without the official ground truth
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

# ELLIOT_LOC_PARITY_TASKS=loc_box_lvis,... restricts every check to those tasks.
_only = [t for t in os.environ.get("ELLIOT_LOC_PARITY_TASKS", "").split(",") if t]
if _only:
    BENCHMARKS = {t: BENCHMARKS[t] for t in _only}

assert orig_run is not p_run and orig_parse is not p_parse

failures = []
skipped = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


# ---------------------------------------------------------------- A. records
records = {}
for task, b in BENCHMARKS.items():
    image_root = Path("/root")
    if b.images and b.images.endswith(".parquet"):
        # ODinW13: images and per-dataset COCO ground truth are written from
        # the parquet; the ground truth is read by both sides' scorer.
        image_root = TMP_ROOT / "odinw13"
        p_data.materialize_odinw_once(
            DATA / b.repo.replace("/", "__") / b.images, image_root
        )
    records[task] = p_data.build_records(b, DATA / b.repo.replace("/", "__"), image_root)


def record_key(r):
    """Point rows give one query per category of an annotation row."""
    key = (r["benchmark_dataset"], r["benchmark_protocol"], r["source_row"])
    return key + (tuple(r["categories"]),) if r["benchmark_protocol"] == "point" else key


def is_ocr(r):
    return r["benchmark_family"] == "ocr_localization"


by_key = {record_key(r): r for recs in records.values() for r in recs if not is_ocr(r)}
# OCR rows give one query per ten transcriptions of an annotation row.
ocr_chunks = {}
for recs in records.values():
    for r in recs:
        if is_ocr(r):
            ocr_chunks.setdefault(record_key(r), []).append(r)


def compare_ocr(m):
    """The 850 manifest sampled at most ten transcriptions of an OCR row (and
    kept Rex-Omni's unused 'predict' field); the full manifest splits all of
    them into queries of ten. Every sampled transcription must be in one of
    those queries with the same boxes; the other fields are the same."""
    chunks = ocr_chunks[record_key(m)]
    merged = {k: v for c in chunks for k, v in c["gt"].items()}
    diffs = sum(merged.get(k) != v for k, v in m["gt"].items())
    skip = {
        "selection_stratum",
        "image_file",
        "source_annotation",
        "predict",
        "gt",
        "categories",
        "target_count",
        "sample_id",
    }
    diffs += sum(chunks[0].get(k) != v for k, v in m.items() if k not in skip)
    diffs += not set(m["categories"]) <= set(merged)
    image = Path(chunks[0]["image_file"]).relative_to("/root").as_posix()
    return diffs + (not Path(m["image_file"]).as_posix().endswith("/" + image))


wired = {(b.dataset, b.protocol) for b in BENCHMARKS.values()}


def compare_with(rows):
    """Field differences between manifest rows and the rebuilt records."""
    diffs = 0
    for m in rows:
        if is_ocr(m):
            diffs += compare_ocr(m)
            continue
        mine = by_key[record_key(m)]
        # The 850 manifest picked one category per point row and kept every
        # category's masks in gt_mask; the full manifest made one query per
        # category, with a ':qNNNN' suffix. Its other fields are the same.
        sampled_point = m["benchmark_protocol"] == "point" and ":q" not in m["sample_id"]
        for k, v in m.items():
            if k in ("selection_stratum", "image_file", "source_annotation"):
                continue
            if sampled_point and k in ("sample_id", "gt_mask"):
                continue
            if k == "sample_id" and m["benchmark_protocol"] != "point":
                v = v.removesuffix(":q0000")  # full manifests add a query suffix
            diffs += mine.get(k) != v
        image = Path(mine["image_file"]).relative_to("/root").as_posix()
        diffs += not Path(m["image_file"]).as_posix().endswith("/" + image)
    return diffs


def wired_rows(path):
    return [
        r
        for r in map(json.loads, open(path))
        if (r.get("benchmark_dataset"), r.get("benchmark_protocol")) in wired
    ]


manifest = wired_rows(LOC / "manifests/benchmark_850_v4.jsonl")
diffs = compare_with(manifest)
check(
    "A records == 850-manifest rows",
    diffs == 0,
    f"{len(manifest)} manifest rows, {diffs} field differences",
)
for reference in sys.argv[3:]:
    rows = wired_rows(reference)
    diffs = compare_with(rows)
    check(
        f"A records == {Path(reference).name}",
        diffs == 0 and len(rows) > 0,
        f"{len(rows)} rows, {diffs} field differences",
    )
all_records = [r for recs in records.values() for r in recs]
print(
    f"      {len(all_records)} queries in {len(records)} benchmarks; manifest rows per "
    f"dataset: { {d: sum(m['dataset_name'] == d for m in manifest) for d in sorted({m['dataset_name'] for m in manifest})} }"
)

# ---------------------------------------------------------------- B. prompts
# Every prompt family the evaluator defines. "elliot" and "elliot-loc" are
# those of the Elliot models; no recipe in this suite uses them yet, but the
# vendored prompt and parser code covers them, so they are checked too.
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


def synthetic_point_answer(rec):
    """Point answers: labelled JSON points, bare points, or nothing."""
    w, h = rng.uniform(300, 1500), rng.uniform(300, 1500)
    label = rec["categories"][0]
    pts = [[rng.randint(0, 1000), rng.randint(0, 1000)] for _ in range(rng.randint(0, 6))]
    shapes = [
        json.dumps([{"point_2d": p, "label": label} for p in pts]),
        "\n".join(f"[{p[0]}, {p[1]}]" for p in pts),
        "<think>looking</think>" + "; ".join(f"({p[0]}, {p[1]})" for p in pts),
        "I cannot find it.",
        "",
    ]
    return rng.choice(shapes), w, h


def synthetic_answer(rec):
    if rec["benchmark_protocol"] == "point":
        return synthetic_point_answer(rec)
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

tmp = Path(tempfile.mkdtemp(dir=TMP_ROOT))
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
    rows = [
        r
        for r in outputs["plugin"]
        if r["benchmark_dataset"] == ds and r["benchmark_protocol"] == b.protocol
    ]
    official = b.protocol == "box" and ds in p_metrics.FASTEVAL_DATASETS
    if official and not EVALDATA:
        print(
            f"SKIP  E scores identical ({b.protocol}/{ds})  needs ELLIOT_LOC_EVALDATA_DIR"
        )
        skipped.append(f"{b.protocol}/{ds}")
        continue
    od = tmp / f"orig_scores_{b.protocol}_{ds}"
    od.mkdir()
    o_metrics = orig_score.score_group(
        [dict(r) for r in rows], Path(os.environ["EVAL_DATA"]), od, orig_scorer
    )
    o = {
        "primary": orig_score.primary_metric(b.protocol, o_metrics),
        "metrics": o_metrics,
        "diagnostics": orig_score.diagnostics(rows),
    }
    pd = tmp / f"plugin_scores_{b.protocol}_{ds}"
    pd.mkdir()
    official_gt = (
        p_metrics.official_gt_path(ds, b.protocol, [EVALDATA]) if EVALDATA else None
    )
    (group,) = p_metrics.score([dict(r) for r in rows], pd, official_gt)[
        "datasets"
    ].values()
    p = {
        "primary": group["primary_metric"],
        "metrics": group["metrics"],
        "diagnostics": group["diagnostics"],
    }
    if official:
        stem = f"{b.protocol}__{ds}.answer.jsonl"
        inputs = [stem, stem + ".fast_eval.tsv", stem + ".subset_gt.json"]
        same = (od / inputs[1]).is_file() and all(
            (od / f).is_file() == (pd / f).is_file()
            and (not (od / f).is_file() or (od / f).read_bytes() == (pd / f).read_bytes())
            for f in inputs
        )
        check(
            f"E FastEvaluate inputs identical ({b.protocol}/{ds})",
            same,
            "answers, detection TSV and subset ground truth, byte for byte",
        )
        gap = max(
            (abs(o["metrics"][k] - p["metrics"][k]) for k in o["metrics"]), default=0.0
        )
        check(
            f"E scores within 1e-4 ({b.protocol}/{ds})",
            o["metrics"].keys() == p["metrics"].keys()
            and o["diagnostics"] == p["diagnostics"]
            and gap <= 1e-4,
            f"{b.metric}={p['metrics'][b.metric]:.6f}  n={len(rows)}  "
            f"largest difference {gap:.1e}",
        )
    else:
        check(
            f"E scores identical ({b.protocol}/{ds})",
            o == p,
            f"{b.metric}={p['metrics'][b.metric]:.6f}  n={len(rows)}",
        )
    if o != p:
        for part in ("primary", "metrics", "diagnostics"):
            if o[part] != p[part]:
                print(
                    f"      {part}: evaluator {o[part]}\n      {part}: suite     {p[part]}"
                )

if failures:
    print(f"\nFAILED: {failures}")
elif skipped:
    print(f"\nALL PARITY CHECKS PASSED, except SKIPPED: {skipped}")
else:
    print("\nALL PARITY CHECKS PASSED")
sys.exit(1 if failures else 0)
