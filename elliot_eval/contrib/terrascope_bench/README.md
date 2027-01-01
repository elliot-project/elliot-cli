# TerraScope-Bench

Pixel-grounded geospatial reasoning benchmark from *TerraScope: Pixel-Grounded
Visual Reasoning for Earth Observation* (Shu et al., CVPR 2026,
[arXiv:2603.19039](https://arxiv.org/abs/2603.19039)). Each question shows a
256×256 Sentinel-2 RGB patch (10 m per pixel) and asks a multiple-choice
question that needs pixel-level measurement of land cover to answer: how much
of the patch a class covers, how large it is, which of two classes is larger,
whether two classes touch, and how far apart they are.

The suite has two inference backends, picked per model:

- **`terrascope`**, for TerraScope checkpoints. The suite does not
  re-implement inference: it runs TerraScope's own `infer_terrascope_bench.py`,
  unchanged, so it reports the numbers TerraScope's scripts produce.
- **`vlm`**, for any other vision-language model that transformers loads with
  `AutoModelForImageTextToText` (Qwen2.5-VL, Qwen3-VL, InternVL3 `-hf`,
  LLaVA-OneVision, …). It follows the paper's protocol for its baselines
  (Appendix F.2). The scripts behind the paper's baseline numbers were not
  released, so this backend is a re-implementation of that protocol: see
  [the `vlm` backend](#vlm-backend-other-vlms) for what it does and how its
  numbers compare with the paper.

Both backends are scored by the same code, which keeps the logic of
TerraScope's `eval_terrascope_bench.py`.

**Data:** [`sy1998/TerraScope-Bench`](https://huggingface.co/datasets/sy1998/TerraScope-Bench),
file `data/TerraScope_bench.parquet` pinned at revision `c00191b` (Apache-2.0).
It contains 3,549 questions, with images embedded in the file:

| `task_type` | Paper column | Options | Questions | Rows in the file |
|---|---|---|---|---|
| `coverage_percentage` | CA, coverage percentage analysis | 4 | 855 | 984–1838 |
| `absolute_area` | AQ, absolute area quantification | 4 | 855 | 2694–3548 |
| `comparative_ranking` | CR, comparative area ranking | 2 (yes/no) | 855 | 1839–2693 |
| `boundary_detection` | BRD, boundary relationship detection | 2 (yes/no) | 855 | 0–854 |
| `distance_measurement` | DM, distance measurement | 4 | 129 | 855–983 |

The paper's sixth task, building change estimation (BCE, on bi-temporal xBD
pairs), is not in the released data, so it is not evaluated.

**Metrics** (fractions in [0, 1]):

| Metric | Definition |
|---|---|
| `avg_accuracy` (primary) | Mean of the per-task accuracies, as in the paper's "Avg." column. Computed over the task types present in the run. |
| `accuracy` | Correct answers / all questions: the `OVERALL` line of `eval_terrascope_bench.py` |
| `acc_CA`, `acc_AQ`, `acc_CR`, `acc_BRD`, `acc_DM` | Accuracy on one task type |
| `n_samples`, `n_correct`, `n_task_types`, `n_empty_response`, `n_samples_<task>` | Counts, for auditing a run |
| `max_new_tokens`, `n_hit_token_limit` | `vlm` backend only: the generation cap and how many replies reached it |

The result's `configs` entry records the backend that ran (`"backend"`).

### Comparing with the paper

- **Five tasks, not six.** The paper's "Avg." includes BCE, so `avg_accuracy`
  is not comparable to it (TerraScope: 68.9). Compare per-task columns
  instead. For reference, the mean of TerraScope's five published columns
  (73.2, 70.2, 71.8, 80.0, 65.9) is 72.2.
- **No mask IoU.** The paper also scores the segmentation masks TerraScope
  produces while it reasons (IoU against ground-truth masks). The release has
  no ground-truth masks and no IoU code, and the inference script discards the
  masks. The suite therefore reports no IoU. The key is absent from the
  result instead of being written as 0.

---

## How questions are asked and scored

### `terrascope` backend (TerraScope checkpoints)

Everything below comes from TerraScope's scripts and checkpoint. The suite
changes none of it.

- **Prompt.** A fixed instruction, then `<image>\n{question}\n`, then one line
  `"{key}. {option}\n"` per option, in key order. The instruction is:
  *"A conversation between User and Assistant. The user asks a question, and
  the Assistant solves it. The Assistant first thinks about the reasoning
  process in their mind and then provides the user a concise final answer in a
  short word or phrase. The reasoning process and answer are enclosed within
  `<think> </think>` and `<answer> </answer>` tags, respectively, i.e.,
  `<think> reasoning process here </think><answer> answer here </answer>`"*.
- **Image preprocessing.** The checkpoint does this itself: dynamic tiling into
  448×448 tiles (1–12 tiles plus a thumbnail) for the InternViT encoder,
  plus SAM-2 preprocessing for the grounding encoder.
- **Decoding.** Greedy decoding: `predict_forward_with_grounding(max_tokens_per_seg=8)`
  takes the argmax token at every step until EOS or 8,192 tokens, feeding
  `[SEG]` masks back into the reasoning as it goes. Weights load in bf16
  (`torch_dtype="auto"` takes the dtype from the checkpoint's config).
  Flash-attention 2 is used when `flash_attn` is importable.
- **Answer extraction** (`infer_terrascope_bench.py`). The script takes the
  text inside `<answer>…</answer>`, or the whole response if there is no such
  tag, and keeps its leading option letter.
- **Scoring** (`eval_terrascope_bench.py`). The scorer is copied into
  [`metrics.py`](metrics.py) with its logic unchanged. It normalises the
  prediction and the ground truth to a letter A–D. If no answer was
  extracted, it looks for a letter inside `<answer>…</answer>`. A question
  counts as correct only if the two letters are equal.

### `vlm` backend (other VLMs)

The paper evaluated its baselines with each model's own inference code under
one protocol (Appendix F.2). Those scripts were not released, so
[`vlm.py`](vlm.py) implements the protocol as the paper describes it:

- **Prompt.** One user turn with the image, then `{question}\n`, one line
  `"{key}. {option}\n"` per option in key order (the layout of TerraScope's
  script), then the paper's instruction *"Please respond with only the option
  letter (A, B, C, or D) corresponding to your answer."* No system prompt.
- **Model.** `AutoProcessor` and `AutoModelForImageTextToText` in bf16, the
  model's own chat template and image preprocessing.
- **Decoding.** Greedy (`do_sample=False`), at most
  `TERRASCOPE_BENCH_MAX_NEW_TOKENS` new tokens (default 4096, enough for
  reasoning models).
- **Answer extraction.** The first standalone letter A–D in the reply, the
  paper's `\b[A-D]\b`. When the reply contains `</think>`, only the text after
  the last one is searched, so that a letter a reasoning model mentions while
  thinking is not taken as its answer. The paper does not say how it handled
  this.
- **Scoring.** The same comparison as for TerraScope. A reply without an
  option letter is wrong.

A checkpoint that `AutoModelForImageTextToText` cannot load fails the job,
instead of producing a score. Models that need their own remote code and
`model.chat()` (for example the original `OpenGVLab/InternVL3-8B`) are run
through their transformers-native conversions (`OpenGVLab/InternVL3-8B-hf`).

### Invalid outputs

**Invalid outputs count as wrong.** The following are scored as incorrect and
stay in the denominator, as in the original evaluation:

- an empty response (both backends store `""` when generation raises),
- a response with no option letter,
- an answer that cannot be parsed.

`n_empty_response` reports how many responses were empty. Two cases stop the
job with an error instead of producing a score:

- **Every response is empty.** The model never answered (for example a model
  the script cannot drive, or CUDA running out of memory). Without this check
  the run would report 0.
- **A question has no record.** The script silently skips rows whose image it
  cannot decode. The suite checks that it gets back exactly one record per
  question, in order, and refuses to score a subset of the benchmark. The
  `vlm` backend applies the same check.

---

## Prerequisites

### 1. Clone TerraScope (`terrascope` backend only)

```bash
git clone https://github.com/shuyansy/Earth-Observation-VLMs /path/to/Earth-Observation-VLMs
```

`TERRASCOPE_DIR` must point at its `TerraScope/` folder, the one that contains
`projects/terrascope/evaluation/infer_terrascope_bench.py`. The suite was
validated against commit `7f2e9ac`.

### 2. Configure clusters.yaml

Add the following to your cluster entry in `elliot_eval/resources/clusters.yaml`:

```yaml
my-cluster:
  # Keep the existing cluster settings.
  HF_HOME: "/path/to/large/filesystem/huggingface"     # checkpoints + data
  TERRASCOPE_DIR: "/path/to/Earth-Observation-VLMs/TerraScope"  # TerraScope models only
  GPUS_PER_NODE: 4                                     # one inference process per GPU
```

Each GPU runs one inference process on a contiguous slice of the questions,
and each process holds a full bf16 copy of the model. `TERRASCOPE_DIR` is
checked when a TerraScope model runs; other models do not need it.

### 3. Create a venv

The two backends need different transformers versions, so each has its own
venv. Pass the one that matches the model to `--venv-path`.

**`terrascope` backend.** TerraScope's checkpoint code needs the stack it was
released with:

```bash
uv venv --python 3.12 terrascope-venv
source terrascope-venv/bin/activate
uv pip install -e .

# torch 2.3 is built against NumPy 1.x: keep numpy < 2. pandas 3 and pyarrow 26
# require NumPy 2, hence the pins. peft needs setuptools at import time.
uv pip install "torch==2.3.1" "torchvision==0.18.1" \
    "transformers==4.42.3" "peft==0.11.1" "timm==1.0.9" \
    einops accelerate "numpy<2" "pandas==2.3.3" "pyarrow==25.0.1" pillow tqdm setuptools

# flash-attn pre-built wheel (Python 3.12 / CUDA 12 / torch 2.3)
uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.3cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
```

> For a different Python / CUDA / torch combination, find the matching
> flash-attn wheel at <https://github.com/Dao-AILab/flash-attention/releases>.

**`vlm` backend.** A recent transformers, so that current VLMs load natively:

```bash
uv venv --python 3.12 terrascope-vlm-venv
source terrascope-vlm-venv/bin/activate
uv pip install -e .
uv pip install "torch==2.6.0" "torchvision==0.21.0" \
    "transformers==4.57.6" accelerate pillow pandas pyarrow
```

### What gets auto-downloaded

`elliot-eval schedule` downloads the following on the login node, so compute
nodes do not need internet access:

| Asset | HF repo | Size |
|---|---|---|
| Questions and images | `sy1998/TerraScope-Bench`, `data/TerraScope_bench.parquet` @ `c00191b` | 254 MB |
| The model under evaluation, e.g. TerraScope | `sy1998/TerraScope` | 30 GB |

The model is staged like any `--models` entry. TerraScope's SAM-2 grounding
encoder is part of its checkpoint. All assets are cached under `$HF_HOME/hub`.

To use a local copy of the benchmark file instead of the Hub, set
`TERRASCOPE_BENCH_PARQUET=/path/to/TerraScope_bench.parquet`. It needs the
columns `image`, `question`, `candidates`, `answer` and `task_type`.

---

## Running

```bash
elliot-eval schedule \
  --models sy1998/TerraScope \
  --task-groups image-terrascope-bench \
  --venv-path ~/terrascope-venv
```

Quick check on the first 20 questions:

```bash
elliot-eval schedule \
  --models sy1998/TerraScope \
  --task-groups image-terrascope-bench \
  --venv-path ~/terrascope-venv \
  --limit 20
```

Another VLM, with the `vlm` venv:

```bash
elliot-eval schedule \
  --models Qwen/Qwen2.5-VL-7B-Instruct \
  --task-groups image-terrascope-bench \
  --venv-path ~/terrascope-vlm-venv
```

`--limit N` evaluates the first N rows of the file. The file is ordered by
task type, so a small limit covers boundary detection only, and
`avg_accuracy` then equals `acc_BRD`.

On a machine without Slurm, for example an interactive GPU session, add
`--local`.

`--load-in-4bit` and `--load-in-8bit` have no effect here. Both backends load
the model in bf16, and the scheduler warns that contrib rows run at full
precision.

### Collecting results

```bash
elliot-eval collect /path/to/evals --output-csv results.csv
```

The primary metric in the CSV is **`avg_accuracy`**.

### Output files

Next to each result `<id>.json` the suite writes:

- `<id>.samples.jsonl`: one line per question, with its row in the benchmark
  file, the model's response, the extracted and ground-truth answers, the task
  and whether it was scored correct;
- `<id>.logs/shard_<i>.log`: the console output of each inference process.

---

## Models

| Model | Backend | Notes |
|---|---|---|
| `sy1998/TerraScope`, or any Hub id or path whose last component contains `terrascope` | `terrascope` | TerraScope's own script; needs `TERRASCOPE_DIR` |
| A local checkpoint directory whose remote code defines `predict_forward_with_grounding()` | `terrascope` | Fine-tuned TerraScope checkpoints, whatever the folder is called |
| Anything else (default) | `vlm` | Must load with `AutoModelForImageTextToText`; otherwise the job fails |

TerraScope's script calls `model.predict_forward_with_grounding()`, which only
TerraScope checkpoints define, so every other model goes to the `vlm` backend.

---

## Reference results

### TerraScope (`terrascope` backend)

These are TerraScope's scores (`sy1998/TerraScope` @ `a233326`) on H200 GPUs.
The suite was checked against TerraScope's own scripts run directly
(`infer_terrascope_bench.py`, then `eval_terrascope_bench.py`, at commit
`7f2e9ac`). With one GPU and with two GPUs, all 3,549 responses were
identical, so every score is identical too. Values are in percent; the result
JSON stores fractions.

| | CA | AQ | CR | BRD | DM | `avg_accuracy` | `accuracy` |
|---|---|---|---|---|---|---|---|
| This suite, identical to the original scripts | 73.33 | 69.94 | 72.51 | 77.08 | 63.57 | 71.29 | 72.87 |
| Paper, Table 1 | 73.2 | 70.2 | 71.8 | 80.0 | 65.9 | 72.2 (mean of the five) | not reported |

Decoding is greedy over a long reasoning chain, which makes it sensitive to
bf16 numerics. A different GPU type can therefore change a few answers: on an
A40, one of the first 20 questions came out differently. Compare runs made on
the same GPU type.

Each inference process uses about 19 GB of GPU memory. The full benchmark took
42 minutes on two H200s, including model loading. On one H200 it took between
68 minutes and 2 hours 11 minutes, depending on the node.

### Other VLMs (`vlm` backend)

Full runs on H200 GPUs, two GPUs per model (5 to 8 minutes), next to the
paper's Table 1. Values are in percent.

| Model | | CA | AQ | CR | BRD | DM | Mean of the five |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-VL-7B-Instruct` | This suite | 26.2 | 39.3 | 55.8 | 57.5 | 20.9 | 40.0 |
| | Paper, Table 1 | 25.3 | 33.5 | 55.7 | 67.7 | 23.3 | 41.1 |
| `OpenGVLab/InternVL3-8B-hf` | This suite | 25.4 | 38.3 | 58.5 | 60.9 | 25.6 | 41.7 |
| | Paper, Table 1 (InternVL3-8B) | 22.3 | 26.3 | 57.2 | 67.0 | 18.6 | 38.3 |

The numbers are of the same order as the paper's but do not match column by
column. BRD is 6 to 10 points lower and AQ 6 to 12 points higher. The runs
themselves are clean:

- no empty responses and no reply reached the token cap;
- the models answered with a single letter almost every time (Qwen2.5-VL
  replied "None of the …" to 15 questions, which count as wrong);
- on BRD, the predicted Yes/No split is close to the ground truth's, so the
  gap is not a bias towards one option.

The paper describes the protocol but not every detail of the original runs,
and its baseline scripts are not available, so the cause cannot be pinned
down. These differences are possible causes:

- the full prompt template (the paper gives only the final instruction);
- inference code: the paper used each model's official repository; this
  backend uses transformers, and the `-hf` conversion of InternVL3;
- the data: TerraScope itself, run with its own unchanged scripts, also scores
  2.9 points below the paper on BRD.

Compare `vlm`-backend models with each other, on the same GPU type, rather than
with the paper's baseline rows.
