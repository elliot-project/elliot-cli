# Elliot localization

The Elliot localization evaluator
([oshapio/elliot-localization-eval](https://github.com/oshapio/elliot-localization-eval),
Rex-Omni protocol) as an elliot-cli suite. It scores exactly what the
standalone evaluator scores: the same prompts, parser, inference loop and
scorer, copied in unchanged.

**Wired so far:** RefCOCOg val and test, box referring, for Qwen3.5 models.

| Task group | Tasks | Queries | Headline metric |
|---|---|---|---|
| `localization-refcocog` | `loc_box_refcocog_val`, `loc_box_refcocog_test` | 4,889 + 9,577 | `Acc@IoU0.5` |
| `loc-box-refcocog-val` / `loc-box-refcocog-test` | one each | | |
| `localization` | every task of the suite | | |

## Running

The venv needs vLLM and the scorer's dependencies. The suite does not install
them, as with the other contrib suites:

```bash
uv venv --python 3.12 loc-venv && source loc-venv/bin/activate
uv pip install -e /path/to/elliot-cli
uv pip install "vllm>=0.24,<0.25" transformers pillow numpy pycocotools shapely tqdm
```

```bash
oellm-eval schedule \
  --models Qwen/Qwen3.5-2B \
  --task-groups localization-refcocog \
  --venv-path loc-venv
```

Add `--limit 20` for a smoke run. The model runs on one GPU (`GPUS_PER_NODE`
is not used yet).

## What a run writes

`results` in the elliot-cli JSON hold every numeric metric: `Acc@IoU0.5`
(headline), the Rex-Omni F1 sweep `F1@0.5` ... `F1@0.95` and `F1@mean`, plus
`parse_rate` and `error_rate`. The `elliot_localization` block records the
recipe, prompt family and protocol, evaluator commit, data revision,
generation settings and diagnostics.

Next to the results, `<result stem>.elliot_localization/` keeps what the
standalone evaluator writes:

- `manifest.jsonl`, `adapter_config.json`: the frozen inputs
- `predictions.jsonl` (+ `.meta.json`): one row per query with the prompt,
  raw model response, parsed boxes and token counts
- `scores.json`: the evaluator's score layout, for re-scoring and comparison

## Models: recipes

A recipe is the model-specific part: prompt family, inference adapter and
vLLM settings (`adapter.py`). It is picked from the model name at schedule
time and passed on as `elliot_localization:<recipe>`.

| Recipe | Matched names | Prompt family | Settings from |
|---|---|---|---|
| `qwen35` | `qwen3.5`, `qwen3_5` | `qwen` (0-1000 integers) | `evaluator/configs/baselines/qwen35_vllm.json` |

An unknown model is refused at schedule time. For a checkpoint whose path
does not name the model, put the recipe in a jobs CSV:

```csv
model_path,task_path,n_shot,eval_suite
/path/to/hf-exports/58552791,loc_box_refcocog_val,0,elliot_localization:qwen35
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
| `ELLIOT_LOC_MAX_NEW_TOKENS` | 4096 | Generation budget |
| `ELLIOT_LOC_RETRY_MAX_NEW_TOKENS` | 0 | Rerun answers that hit the budget with this one (0 = off) |
| `ELLIOT_LOC_EVALDATA_DIR` | unset | Use an existing EvalData directory |

The defaults are those of the evaluator's launchers
(`orchestration/vllm_benchmark.sbatch`, `run_shard.sh`), which produced the
published numbers. With greedy decoding, the same vLLM version and the same
batch size give the same answers; a different batch size can change a few.

## Same results as the standalone evaluator

`_vendor/` holds the evaluator's files, byte-identical except for import
lines: `tasks.py` (prompts), `localization_parsing.py` (parser), `run.py`
(inference loop: batching, retries, per-sample errors, resume),
`baseline_vllm.py` (vLLM adapter) and Rex-Omni's `other_metric.py` (scorer).
`tests/test_elliot_localization.py` checks each against its source SHA-256.
`metrics.py` copies the few scoring functions that live in the evaluator's
command-line scripts.

`scripts/elliot_localization_parity.py` compares the suite with a checkout of
the evaluator on all 14,466 RefCOCOg val+test queries, without a GPU:

```text
PASS  A records == 850-manifest rows  100 manifest rows, 0 field differences
PASS  B prompts identical  72330 prompts, 0 differ
PASS  C parsing identical  43398 answers, 0 differ
PASS  D inference-loop records identical  14466 records, 15 simulated per-sample errors on both sides
PASS  E scores identical (RefCOCOg_val)  Acc@IoU0.5=0.377991  F1@mean=0.232215  n=4889
PASS  E scores identical (RefCOCOg_test)  Acc@IoU0.5=0.383314  F1@mean=0.232286  n=9577
```

(The scores above come from synthetic answers, not a model.)

## Adding a benchmark

A benchmark with an already wired protocol is one entry in `benchmarks.py`.
Other protocols (detection, points, GUI, OCR) need their scorer added to
`metrics.py`; other models need a recipe in `adapter.py`.
