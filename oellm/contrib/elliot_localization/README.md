# Elliot localization

The Elliot localization evaluator (Rex-Omni protocol) as an elliot-cli suite. It scores exactly what the
standalone evaluator scores: the same prompts, parser, inference loop and
scorer, copied in unchanged.

**Wired:** all 44 benchmarks of the evaluator's full suite (228,133 queries), for Qwen3.5 models.

| Task (group = task with `-`) | Benchmark | Queries | Headline metric |
|---|---|---|---|
| `loc_box_refcocog_val` | RefCOCOg val, referring | 4,889 | `Acc@IoU0.5` |
| `loc_box_refcocog_test` | RefCOCOg test, referring | 9,577 | `Acc@IoU0.5` |
| `loc_box_humanref` | HumanRef, referring (several people per query) | 5,000 | `F1@mean` |
| `loc_box_visdrone` | VisDrone, dense detection | 1,610 | `F1@mean` |
| `loc_box_dense200` | Dense200, dense detection | 200 | `F1@mean` |
| `loc_box_doclaynet` | DocLayNet, document layout | 6,480 | `F1@mean` |
| `loc_box_m6doc` | M6Doc, document layout | 2,724 | `F1@mean` |
| `loc_box_coco` | COCO val2017, detection (official COCO AP by FastEvaluate) | 4,952 | `F1@mean` |
| `loc_box_lvis` | LVIS v1 val, detection (official LVIS AP by FastEvaluate) | 19,626 | `F1@mean` |
| `loc_ocr_totaltext` | TotalText, a box per supplied word | 363 | `F1@mean` |
| `loc_ocr_sroie` | SROIE, a box per supplied text line | 1,815 | `F1@mean` |
| `loc_ocr_ic15` | IC15, a box per supplied word | 513 | `F1@mean` |
| `loc_ocr_hiertext` | HierText, a box per supplied text line | 7,245 | `F1@mean` |
| `loc_point_coco` | COCO, pointing | 14,599 | `F1@0.5` |
| `loc_point_lvis` | LVIS, pointing | 69,999 | `F1@0.5` |
| `loc_point_dense200` | Dense200, pointing | 187 | `F1@0.5` |
| `loc_point_visdrone` | VisDrone, pointing | 7,929 | `F1@0.5` |
| `loc_point_humanref` | HumanRef, pointing | 4,964 | `F1@0.5` |
| `loc_point_refcocog_val` | RefCOCOg val, pointing | 4,875 | `F1@0.5` |
| `loc_point_refcocog_test` | RefCOCOg test, pointing | 9,559 | `F1@0.5` |
| `loc_gui_screenspot_v2` | ScreenSpot-v2, GUI grounding | 1,272 | `accuracy` |
| `loc_gui_screenspot_pro` | ScreenSpot-Pro, GUI grounding | 1,581 | `accuracy` |
| `loc_box_refcoco_val` / `_testa` / `_testb` | RefCOCO (unc), referring | 10,834 / 5,657 / 5,095 | `Acc@IoU0.5` |
| `loc_box_refcocoplus_val` / `_testa` / `_testb` | RefCOCO+ (unc), referring | 10,758 / 5,726 / 4,889 | `Acc@IoU0.5` |
| `loc_box_odinw13_<dataset>` (13) | ODinW13, detection of every dataset category | 4,938 in all | `mAP` |
| `loc_point_refspatial_location` / `_placement` / `_unseen` | RefSpatialBench, spatial pointing | 100 / 100 / 77 | `accuracy` |

Groups: one per task (`loc-box-humanref`, ...), `localization-refcocog`
(val + test), `localization-coco-lvis`, `localization-ocr`, `localization-point`, `localization-gui`,
`localization-refcoco`, `localization-odinw13`, `localization-refspatial` and `localization`
(every task).

COCO and LVIS boxes are scored as the evaluator scores them: Rex-Omni's
FastEvaluate (C++, vendored in `_vendor/fastevaluate/`) computes the official
COCO/LVIS evaluation against the official ground truth, and Rex-Omni's
summary turns it into F1. `fastevaluate.py` compiles it on first use into a
cache (`$ELLIOT_LOC_FASTEVAL_DIR`, else under `$HF_HOME`), which needs a C++
compiler, the Python headers and setuptools.

OCR queries supply the transcriptions and ask for their boxes, at most ten
per query, as the evaluator's full-suite manifest builder splits them; the
Rex-Omni scorer matches boxes by their text.

Before inference the suite checks that every query's image exists, and stops
otherwise.

RefCOCO/RefCOCO+, ODinW13 and RefSpatialBench are built as the evaluator's
extra-benchmark builder builds them, from the same sources:

- RefCOCO and RefCOCO+ from the REFER parquet mirrors (`jxu124/refcoco`,
  `jxu124/refcocoplus`): every referring sentence of a split is one query
  (the file called `test` holds testA), with the raw COCO box. The COCO
  train2014 images come from lmms-lab's RefCOCO/RefCOCO+ parquets of the
  same split, which hold every image of those splits as the original COCO
  JPEG bytes; they are written once as `coco/train2014/<COCO name>`. Scored
  by the accuracy of the first box at IoU 0.5.
- ODinW13 from `kcz358/ODinW-13`: one query per image asking for every
  category of its dataset, absent ones included. The images and each
  dataset's COCO ground truth are written from the parquet once; scored by
  COCO box AP (pycocotools) with every confidence 1, as in Qwen3-VL's
  evaluation.
- RefSpatialBench from `BAAI/RefSpatial-Bench`: the released spatial
  question, with each family's answer instruction; scored by the share of
  predicted points inside the region's mask, averaged over questions.

Point queries are built as the evaluator's full-suite manifest builder builds
them: one query per mask category of each annotation row, scored against that
category's masks (a point is correct inside an object mask). Rows without
masks are skipped, which is why the counts are below the annotation files'.

## Running

The venv needs vLLM and the scorer's dependencies. The suite does not install
them, as with the other contrib suites:

```bash
uv pip install "vllm==0.24.0" "transformers==5.12.1" "pillow==12.3.0" numpy pycocotools shapely tqdm setuptools
```

These are the versions of the evaluator's reference runs (with torch 2.11.0,
which vLLM 0.24.0 pins). Newer transformers releases fail at vLLM's start-up
("Found 1 <|image_pad|> tokens in the text but no images were passed").

```bash
oellm-eval schedule \
  --models Qwen/Qwen3.5-2B \
  --task-groups localization-refcocog \
  --venv-path /path/to/venv
```

Add `--limit 20` for a smoke run.

### Several GPUs

With `GPUS_PER_NODE` above 1 (or several devices in `CUDA_VISIBLE_DEVICES`)
the queries are split as the evaluator's `run_shard.sh` splits them: shard
*i* answers every *N*-th query on its own GPU, in its own process, and the
shards are merged with exact coverage. Each shard needs its own CPU cores for
vLLM's start-up; give a 4-GPU job about 32 (`CPUS_PER_TASK=32`) and 400 GB.

### Resuming

The working folder is keyed by everything that determines the predictions
(task, model, recipe, settings, number of GPU groups, data revision,
evaluator commit) under `$EVAL_OUTPUT_DIR/elliot_localization_work/` (or
`$ELLIOT_LOC_WORK_ROOT`). Scheduling the same evaluation again, for example
after a job hit its time limit, continues from the predictions already
written; a lock refuses a second job on the same evaluation while one runs.

### On Leonardo

Tested with an existing vLLM 0.24 venv (Python 3.11) and this checkout on
`PYTHONPATH`; elliot-cli's own `requires-python` is 3.12, so it is not
pip-installed into that venv. Set the account and folders of your own
allocation; exported variables take precedence over `clusters.yaml`:

```bash
export PYTHONPATH=/path/to/elliot-cli
export ACCOUNT=<your account> PARTITION=boost_usr_prod QOS=boost_qos_dbg
export HF_HOME=<scratch dir with space> EVAL_BASE_DIR=<runs dir> EVAL_OUTPUT_DIR=<runs dir>
export GPUS_PER_NODE=4 CPUS_PER_TASK=32 SLURM_MEM=400G
# boost_qos_dbg accepts 4 queued jobs per user; elliot-cli sizes its job array
# from QUEUE_LIMIT minus your queued jobs.
export QUEUE_LIMIT=4
/path/to/venv/bin/python -c "from oellm.main import main; main()" schedule \
  --models /path/to/Qwen3.5-2B --task-groups localization-refcocog \
  --venv-path /path/to/venv --slurm-template-var '{"TIME":"00:30:00"}'
```

`boost_qos_dbg` stops jobs after 30 minutes. With 4 GPUs RefCOCOg val,
VisDrone, Dense200 and HumanRef finish in one job; M6Doc took two and
DocLayNet three, each continuing where the previous one stopped.

## What a run writes

`results` in the elliot-cli JSON hold every numeric metric: `Acc@IoU0.5`
(headline), the Rex-Omni F1 sweep `F1@0.5` ... `F1@0.95` and `F1@mean`, plus
`parse_rate` and `error_rate`. The `elliot_localization` block records the
recipe, prompt family and protocol, evaluator commit, data revision,
generation settings and diagnostics.

The working folder (see *Resuming*; its path is in the results JSON) keeps
what the standalone evaluator writes:

- `manifest.jsonl`, `adapter_config.json`: the frozen inputs
- `predictions.jsonl`: one row per query with the prompt, raw model
  response, parsed boxes and token counts (with several GPUs also
  `shard_<i>.jsonl` and `shard_<i>.log`)
- `scores.json`: the evaluator's score layout, for re-scoring and comparison

## Models: recipes

A recipe is the model-specific part: prompt family, inference adapter and
vLLM settings (`adapter.py`). It is picked from the model name at schedule
time and passed on as `elliot_localization:<recipe>`.

| Recipe | Matched names | Prompt family | Settings from |
|---|---|---|---|
| `qwen35` | `qwen3.5`, `qwen3_5` | `qwen` (0-1000 integers) | `evaluator/configs/baselines/qwen35_vllm.json` |
| `elliot` | `elliot` and `sft` | `elliot` (plain text, decimal 0-1) | `evaluator/configs/current/elliot_vllm.json` with `family: "elliot"`, no `output_format` |

`elliot` runs Elliot SFT checkpoints, which answer in plain text with decimal
0-1 coordinates, through the evaluator's Elliot vLLM adapter
(`_vendor/elliot_vllm_adapter.py`). vLLM loads the Elliot architecture from a
model plugin, vendored as its own package in `_vendor/elliot_vllm_plugin`;
install it once into the evaluation environment:

```bash
uv pip install oellm/contrib/elliot_localization/_vendor/elliot_vllm_plugin qwen-vl-utils
```

A run without it stops before loading any data. Elliot checkpoints ship
their own model code; transformers cannot load it from a cached snapshot (it
looks for the code files next to the resolved `blobs/` file), so a checkpoint
given by its Hugging Face name is first made into a plain folder of hard links
under `$HF_HOME/elliot_localization/models/`, once per revision. A local
checkpoint folder is used as it is. Name matching picks `elliot`
for paths containing both `elliot` and `sft`. Checkpoints trained on the
0-1000 / coordinate-token formats answer differently and need another recipe;
for a checkpoint whose path is ambiguous, name the recipe in a jobs CSV.

On H100 nodes whose CUDA headers are not readable (vLLM cannot JIT-build
FlashInfer kernels there), set `VLLM_USE_FLASHINFER_SAMPLER=0` and use vLLM's
Triton GDN prefill kernel (`gdn_prefill_backend: triton`, the A100 default).
Greedy decoding gives the same answers with either sampler. On nodes where
`/usr/local/cuda` exists but is not readable, FlashInfer fails already at
import (it loads `libcudart.so.12` from there); point `CUDA_LIB_PATH` at an
empty folder.

An unknown model is refused at schedule time. For a checkpoint whose path
does not name the model, put the recipe in a jobs CSV:

```csv
model_path,task_path,n_shot,eval_suite
/path/to/checkpoint-1000,loc_box_refcocog_val,0,elliot_localization:qwen35
```

## Data

Annotations and images come from
[`Mountchicken/Rex-Omni-EvalData`](https://huggingface.co/datasets/Mountchicken/Rex-Omni-EvalData),
pinned to revision `daff862b`. The login node downloads only the files the
scheduled tasks read (RefCOCOg: its annotation file and `coco.tar.gz`,
3.9 GB). The first job to need the images extracts them once into
`$HF_HOME/elliot_localization/<revision>/`; later jobs reuse them.

`ELLIOT_LOC_EVALDATA_DIR` can point at an existing extracted `EvalData`
directory (the layout `download_evaldata.sh` creates) instead.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `ELLIOT_LOC_BATCH_SIZE` | 64 | Requests per vLLM `generate` call |
| `ELLIOT_LOC_MAX_NUM_SEQS` | recipe's (16 for `qwen35`) | Sequences one vLLM engine decodes at once |
| `ELLIOT_LOC_MAX_NEW_TOKENS` | 4096 | Generation budget |
| `ELLIOT_LOC_RETRY_MAX_NEW_TOKENS` | 0 | Rerun answers that hit the budget with this one (0 = off) |
| `ELLIOT_LOC_EVALDATA_DIR` | unset | Use an existing EvalData directory |

The defaults are those of the evaluator's launchers
(`orchestration/vllm_benchmark.sbatch`, `run_shard.sh`), which produced the
published numbers. With greedy decoding, the same vLLM version and the same
batch size give the same answers; a different batch size can change a few.

The defaults keep a 2B model far below what a GPU can serve: each GPU decodes
16 answers at a time and waits for the slowest answer of every 64. For
throughput, raise both, e.g. `ELLIOT_LOC_MAX_NUM_SEQS=128
ELLIOT_LOC_BATCH_SIZE=1024`; scores can then move slightly against runs made
with the defaults (see above).

## Same results as the standalone evaluator

`_vendor/` holds the evaluator's files, byte-identical except for the
substitutions listed in `_vendor/__init__.py` (import lines, and the unused
Rex-Omni path of `baseline_vllm.py`). `tests/test_elliot_localization.py`
checks each against its source SHA-256. Where each part of a benchmark lives:

| Part | File |
|---|---|
| How a kind of question (detection, referring, pointing, OCR, GUI) is asked, how its answer is read, its own scorer | `_vendor/kinds/<kind>.py` |
| How each prompt family (`qwen`, `rex-omni`, `elliot`, `elliot-loc`) is worded, and its coordinates | `_vendor/prompts/<family>.py` |
| Which kind and which scorers a benchmark uses for its boxes, points or GUI clicks | `_vendor/benchmarks/<benchmark>.py` |
| The scorers those name (`rex_f1`, `official_ap`, `accuracy_at_iou05`, `gui_hit_rate`) | `_vendor/scorers.py` |
| Putting kind, wording and output format together into the prompt | `_vendor/tasks.py` |
| Inference loop: batching, retries, per-sample errors, resume | `_vendor/run.py` |
| vLLM adapter | `_vendor/baseline_vllm.py` |
| Rex-Omni's scorer | `_vendor/other_metric.py` |
| Where each benchmark's data comes from and how rows are built | `benchmarks.py`, `data.py` (this suite) |

Rex-Omni code (`other_metric.py` and the Rex-Omni prompt templates in
`prompts/rex_omni.py`) is under the [IDEA License 1.0](_vendor/LICENSE-Rex-Omni),
which permits non-commercial research use only; both files start with its
notice. `metrics.py` uses the vendored referring and GUI scorers and copies the
few scoring functions that live in the evaluator's command-line scripts.

`scripts/elliot_localization_parity.py` compares the suite with a checkout of
the evaluator on every query of every benchmark (155,381), without a GPU:

```text
PASS  A records == 850-manifest rows  750 manifest rows, 0 field differences
      155381 queries in 20 benchmarks; manifest rows per dataset: {'COCO': 15, 'Dense200': 65, 'DocLayNet': 50, 'HierText': 50, 'HumanRef': 65, 'IC15': 50, 'LVIS': 15, 'M6Doc': 50, 'RefCOCOg_test': 60, 'RefCOCOg_val': 65, 'SROIE': 50, 'TotalText': 50, 'VisDrone': 65, 'screenspot_v2': 50, 'sspro': 50}
PASS  B prompts identical  776905 prompts, 0 differ
PASS  C parsing identical  466143 answers, 0 differ
PASS  D inference-loop records identical  155381 records, 155 simulated per-sample errors on both sides
PASS  E scores identical (box/RefCOCOg_val)  Acc@IoU0.5=0.377991  n=4889
PASS  E scores identical (box/RefCOCOg_test)  Acc@IoU0.5=0.383314  n=9577
PASS  E scores identical (box/HumanRef)  F1@mean=0.304776  n=5000
PASS  E scores identical (box/VisDrone)  F1@mean=0.009818  n=1610
PASS  E scores identical (box/Dense200)  F1@mean=0.020324  n=200
PASS  E scores identical (box/DocLayNet)  F1@mean=0.097924  n=6480
PASS  E scores identical (box/M6Doc)  F1@mean=0.094016  n=2724
PASS  E scores identical (box/TotalText)  F1@mean=0.202693  n=363
PASS  E scores identical (box/SROIE)  F1@mean=0.026607  n=1815
PASS  E scores identical (box/IC15)  F1@mean=0.132818  n=513
PASS  E scores identical (box/HierText)  F1@mean=0.028328  n=7245
PASS  E scores identical (point/COCO)  F1@0.5=0.024937  n=14599
PASS  E scores identical (point/LVIS)  F1@0.5=0.015711  n=69999
PASS  E scores identical (point/Dense200)  F1@0.5=0.013190  n=187
PASS  E scores identical (point/VisDrone)  F1@0.5=0.001710  n=7929
PASS  E scores identical (point/HumanRef)  F1@0.5=0.065262  n=4964
PASS  E scores identical (point/RefCOCOg_val)  F1@0.5=0.027875  n=4875
PASS  E scores identical (point/RefCOCOg_test)  F1@0.5=0.028414  n=9559
PASS  E scores identical (gui/screenspot_v2)  accuracy=0.339623  n=1272
PASS  E scores identical (gui/sspro)  accuracy=0.173941  n=1581
ALL PARITY CHECKS PASSED
```

(The scores above come from synthetic answers, not a model.)

## Adding a benchmark

A benchmark with an already wired protocol is one entry in `benchmarks.py`.
Other protocols (COCO/LVIS detection, OCR) need their scorer added to
`metrics.py`; other models need a recipe in `adapter.py`.
