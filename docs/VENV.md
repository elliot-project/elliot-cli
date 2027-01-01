# Using Your Own Virtual Environment

## Overview

Instead of using pre-built containers, you can run evaluations with your own Python virtual environment by passing `--venv-path`.

## Choosing your venv

Most evaluations share **one general venv**. A handful of framework-level
suites have hard dependency conflicts and need their own venv:

| Task group(s) | Engine | Venv | Setup |
|---|---|---|---|
| `open-sci-*`, `belebele_*_cf`, all text/multilingual tasks | `lm-eval-harness`, `lighteval` | **general** | [Setup](#setup-general-venv) |
| `image-*`, `video-*`, `audio-*` (modality-prefixed) | `lmms-eval` | **general** | [Setup](#setup-general-venv) |
| `dclm-core-22` | `lm-eval-harness` (pinned 0.4.9.2) | **dclm** | [DCLM-core-22](#dclm-core-22) |
| `reasoning` (GPQA/MATH500/AIME/MBPP/etc.) | `evalchemy` + forked lm-eval | **evalchemy** | [Evalchemy](#evalchemy-reasoning) |

Custom contrib benchmarks bring their own dependency stacks and are
documented in `elliot_eval/contrib/<name>/README.md`:

| Task group(s) | Contrib | README |
|---|---|---|
| `audio-audiobench*` | `audiobench` | [`elliot_eval/contrib/audiobench/README.md`](../elliot_eval/contrib/audiobench/README.md) |
| `regiondial-*` | `regiondial_bench` | [`elliot_eval/contrib/regiondial_bench/README.md`](../elliot_eval/contrib/regiondial_bench/README.md) |
| `image-docvqa2026` | `docvqa2026` | [`elliot_eval/contrib/docvqa2026/README.md`](../elliot_eval/contrib/docvqa2026/README.md) |
| `image-boundingdocs` | `boundingdocs` | [`elliot_eval/contrib/boundingdocs/README.md`](../elliot_eval/contrib/boundingdocs/README.md) |
| `image-terrascope-bench` | `terrascope_bench` | [`elliot_eval/contrib/terrascope_bench/README.md`](../elliot_eval/contrib/terrascope_bench/README.md) |
| `spurious-robustness`, `spurious-imagenet`, `spurious-celeba` | `spurious_robustness` | [`elliot_eval/contrib/spurious_robustness/README.md`](../elliot_eval/contrib/spurious_robustness/README.md) |
| `spurious-urbancars` | `spurious_urbancars` | [`elliot_eval/contrib/spurious_urbancars/README.md`](../elliot_eval/contrib/spurious_urbancars/README.md) |
| `polarity-blindness*` | `polarity_blindness` | [`elliot_eval/contrib/polarity_blindness/README.md`](../elliot_eval/contrib/polarity_blindness/README.md) |
| `timeseries-timesage-ev` | `timesage_ev` | [`elliot_eval/contrib/timesage_ev/README.md`](../elliot_eval/contrib/timesage_ev/README.md) |
| `image-clip-benchmark*` | `clip_benchmark_image` | [`elliot_eval/contrib/clip_benchmark_image/README.md`](../elliot_eval/contrib/clip_benchmark_image/README.md) |
| `audio-clip-benchmark*`, `audio-clip-benchmark-{maeb,mseb,hear}` | `clip_benchmark_audio` | [`elliot_eval/contrib/clip_benchmark_audio/README.md`](../elliot_eval/contrib/clip_benchmark_audio/README.md) |

Use `elliot-eval list-tasks` to see which suite a given task group routes to,
and `elliot-eval doctor --venv-path <venv> --task-groups <groups>` to verify a
venv against the groups you plan to run.

Newer Qwen models (Qwen3-VL, Qwen3.5 and later) need a venv of their own
whatever the task group: see [Newer Qwen models](#newer-qwen-models).

## Setup (general venv)

```bash
# 1. Create venv
uv venv --python 3.12 /path/to/.venv

# 2. Install lmms-eval and ELLIOT Eval with engine extras. One command, so uv picks
#    versions that fit together. Keep lmms-eval at this version, so venvs created
#    on different days run the same engine.
uv pip install --python /path/to/.venv/bin/python "lmms-eval==0.7.4" -e '.[text,image,audio]'

# 3. Install lighteval as an isolated uv tool (datasets version conflict; xxhash 4
#    and huggingface-hub 2 break it)
UV_TOOL_DIR=/path/to/.uv-tools UV_TOOL_BIN_DIR=/path/to/.venv/bin \
  uv tool install --python 3.12 \
    --with "langcodes[data]" --with "pillow" --with "xxhash<4" --with "huggingface-hub<2" \
    "lighteval[multilingual] @ git+https://github.com/huggingface/lighteval.git@64f4f5ae173626509fad6e477ca4ee56ebb26129"

# 4. Load lighteval's tasks once where there is internet (on the login node): the first
#    time it downloads a small file, which fails on compute nodes
/path/to/.uv-tools/lighteval/bin/python -c "from lighteval.tasks.registry import Registry; Registry.load_all_task_configs(load_multilingual=True)"
```

Verify with:
```bash
elliot-eval doctor --venv-path /path/to/.venv --task-groups "open-sci-0.01,image-vqa"
```
(or manually: `/path/to/.venv/bin/python -c 'from lmms_eval.tasks import TaskManager; TaskManager("INFO"); print("OK")'`)

## Usage

```bash
# Text evaluation
elliot-eval schedule \
    --models HuggingFaceTB/SmolLM2-135M-Instruct \
    --task-groups open-sci-0.01 \
    --venv-path /path/to/.venv

# Image evaluation (lmms-eval)
elliot-eval schedule \
    --models path/to/vlm \
    --task-groups image-vqa \
    --venv-path /path/to/.venv
```

## Local runs without CUDA (macOS)

lmms-eval adapters default to `device=cuda`. With `--local` on macOS the job
script targets MPS automatically (`device=mps,device_map=mps`). On any host,
`LMMS_MODEL_ARGS` (comma-separated `key=value` pairs) is appended to lmms-eval's
`--model_args` and takes precedence, for example:

```bash
LMMS_MODEL_ARGS="device=cpu,device_map=cpu" elliot-eval schedule … --local
```

Idefics3-architecture models (SmolVLM, Idefics3) cannot be evaluated with the
pinned lmms-eval and `transformers<4.50`: no dedicated adapter exists and the
generic `huggingface` adapter loads them without a language-model head. The
scheduler refuses them at schedule time.

## Newer Qwen models

Qwen2.5-Omni, Qwen3-VL, Qwen3-Omni and the Qwen3.5 family (Qwen3.5, Qwen3.6 and
Qwen3.8-27B) don't run in the general venv, because of its `transformers<4.50`
pin: Qwen2.5-Omni needs transformers 4.52 or newer, Qwen3-VL and Qwen3-Omni need
4.57 or newer, and the Qwen3.5 family needs 5.2 or newer. Give them a venv of
their own, with the same lmms-eval version as the general venv and a newer
transformers:

```bash
uv venv --python 3.12 /path/to/qwen-venv
uv pip install --python /path/to/qwen-venv/bin/python "lmms-eval==0.7.4" \
    "transformers==5.14.1" "datasets<4" "filelock<4.3" "nltk<3.10" decord2
```

Leave out the `image` extra here: it is what pins transformers below 4.50.
Don't take a newer transformers for Qwen2.5-Omni: from 5.15 on, lmms-eval 0.7.4
gets an error on every question, and the run still finishes and scores empty
answers.
`datasets<4` matches the general venv. `filelock<4.3` is needed because
lmms-eval loads `filelock._api`, which filelock 4.3 removed. `nltk<3.10` is for
OCRBench v2, whose long texts newer versions refuse. `decord2` reads the videos
of the video groups. Keep lmms-eval at this version: others can read datasets
from other repositories than the ones `schedule` pre-downloads, so those tasks
fail on a node without internet.

```bash
elliot-eval doctor --venv-path /path/to/qwen-venv --task-groups image-realworldqa
elliot-eval schedule \
    --models Qwen/Qwen3.5-0.8B \
    --task-groups image-realworldqa \
    --venv-path /path/to/qwen-venv
```

This setup was tested with Qwen3.5-0.8B on `image-realworldqa`.

The omni models and the audio groups need a few more packages in this venv:

```bash
uv pip install --python /path/to/qwen-venv/bin/python "lmms-eval[audio]==0.7.4" \
    moviepy qwen-omni-utils audioread
```

For Qwen3-Omni, also run `export LMMS_MODEL_ARGS=attn_implementation=sdpa` before
`schedule`. Without it lmms-eval asks for flash-attn, which isn't in this venv.
This part was tested on WorldSense videos with tiny copies of both omni models
(random weights), not with the full-size ones.

## Updating lmms-eval

`schedule` refuses a venv whose lmms-eval is older than 0.7.4. To update a venv, run
its install command again: for the general venv step 2 of the
[setup](#setup-general-venv), for the other one the command under
[Newer Qwen models](#newer-qwen-models). The lmms-eval clone of earlier setups is not
needed any more.

With 0.7.4, 32 datasets have new names on the Hub (`lmms-lab/VQAv2` is now
`lmms-lab-encoder/VQAv2`), and the next `schedule` downloads them again. The files are
the same, so if you already have them, link them to the new names first:

```bash
cd "$HF_HOME/hub"
link_datasets() {
    org=$1; shift
    for name in "$@"; do
        if [ -d "datasets--lmms-lab--$name" ] && [ ! -e "datasets--$org--$name" ]; then
            ln -s "datasets--lmms-lab--$name" "datasets--$org--$name"
        fi
    done
}
link_datasets lmms-lab-encoder VQAv2 MMBench MMMU ChartQA DocVQA textvqa MME \
    RealWorldQA ai2d SEED-Bench GQA ScienceQA POPE
link_datasets lmms-eval VideoMMMU egoschema Video-MME ActivityNetQA
link_datasets lmms-lab-audio librispeech fleurs gigaspeech tedlium WenetSpeech \
    covost2_en-zh vocalsound muchomusic common_voice_15 peoples_speech alpaca_audio \
    ClothoAQA openhermes_instruction StepEval-Audio-Paralinguistic voicebench
```

## Why Multiple Install Steps?


The general venv pins `datasets<4.0.0`: lm-eval itself accepts newer versions, but datasets 4 dropped script-based datasets (which `tabfact` still uses) and `lmms-eval` targets `<4.0.0`, while lighteval requires `datasets>=4.0.0`. Installing lighteval as an isolated uv tool (like the containers do) keeps both constraints satisfied in one setup.

## Dependency Summary

| Component | Install | Reason |
|---|---|---|
| `lmms-eval` | `uv pip install "lmms-eval==0.7.4"` | Together with the extras below, so the versions fit |
| `text`, `image`, `audio` extras | `uv pip install '.[text,image,audio]'` | lm-eval 0.4.12 (same as the containers) + transformers pin + audio helpers |
| `Polygon3` | `uv pip install Polygon3` | Only for `image-ocrbench-v2`: scores its text-spotting questions. Built from source, needs a C compiler |
| `lighteval` | `uv tool install …` (isolated) | Needs `datasets>=4.0.0`; conflicts with lm-eval |
| `evalchemy` | `uv pip install '.[evalchemy]'` (own venv) | Forked lm-eval |
| `dclm` | `uv pip install '.[dclm]'` (own venv) | Pinned `lm-eval==0.4.9.2` |

## DCLM-core-22

`dclm-core-22` needs `lm-eval==0.4.9.2` (v0.4.10+ breaks `agieval_lsat_ar` in few-shot). Install in its own venv using the `[dclm]` extra:

```bash
uv venv --python 3.12 dclm-core-venv
uv pip install --python dclm-core-venv/bin/python -e '.[dclm]'
```

The `jeopardy` task is a custom task loaded via `--include_path`. lm-eval `0.4.9.2` has a bug where `pretty_print_task` assumes every task YAML lives under `lm_eval/tasks/`, so it crashes on any `--include_path` task (fixed upstream in [lm-evaluation-harness#3436](https://github.com/EleutherAI/lm-evaluation-harness/pull/3436), but we can't upgrade since 0.4.10+ breaks `agieval_lsat_ar`). Apply the one-line fix to the venv after installing:

```bash
dclm-core-venv/bin/python - <<'PY'
import pathlib, lm_eval.tasks as t
f = pathlib.Path(t.__file__); s = f.read_text()
old = "        relative_yaml_path = yaml_path.relative_to(lm_eval_tasks_path)\n"
new = ("        try:\n"
       "            relative_yaml_path = yaml_path.relative_to(lm_eval_tasks_path)\n"
       "        except ValueError:\n"
       "            relative_yaml_path = yaml_path\n")
if "except ValueError" in s:
    print("already patched:", f)
elif old in s:
    f.write_text(s.replace(old, new)); print("patched:", f)
else:
    raise SystemExit(f"target line not found in {f} (unexpected lm-eval version?)")
PY
```

```bash
elliot-eval schedule \
    --models Qwen/Qwen3-0.6B-Base \
    --task-groups dclm-core-22 \
    --venv-path dclm-core-venv \
    --skip-checks   # skips dataset pre-download AND the environment pre-flight — make sure datasets are already cached
```

> Without `--skip-checks`, the scheduler verifies the venv actually contains
> `lm-eval==0.4.9.2` — running this group on any other lm-eval version
> silently changes the scores.

## Evalchemy (reasoning)

The `reasoning` task group includes 10 benchmarks: GSM8k, IFEval, and MBPP run via lm-eval-harness, while GPQADiamond, MATH500, LiveCodeBench, HumanEval, AIME24, AIME25, and AMC23 run via evalchemy.

> **Note:** The evalchemy versions of GPQA and MATH500 differ from lm-eval-harness. Evalchemy uses free-form generation with CoT reasoning instead of log-likelihood scoring.

We use [Ali's fork](https://github.com/Ali-Elganzory/evalchemy) which includes a [fix to randomize GPQA answer ordering](https://github.com/Ali-Elganzory/evalchemy/tree/fix/randomize-answers-gpqa-diamond) to eliminate positional bias, along with context window safety fixes. The PR is yet to be merged upstream.

1. Clone the repo at the pinned commit:
   ```bash
   git clone https://github.com/Ali-Elganzory/evalchemy.git evalchemy
   cd evalchemy && git checkout 54ac97648230c4c3a22c3a2b93068b5a4e573f8d && cd ..
   ```

2. Create a venv and install dependencies using the `[evalchemy]` extra:
   ```bash
   uv venv --python 3.12 evalchemy-venv
   uv pip install --python evalchemy-venv/bin/python -e '.[evalchemy]'
   ```

3. Run with `EVALCHEMY_DIR` pointing to the cloned repo:
   ```bash
   export HF_ALLOW_CODE_EVAL=1  # required by MBPP
   EVALCHEMY_DIR=$(pwd)/evalchemy elliot-eval schedule \
       --models HuggingFaceTB/SmolLM2-135M \
       --task-groups reasoning \
       --venv-path evalchemy-venv \
       --skip-checks
   ```

> **Note:** `HF_ALLOW_CODE_EVAL=1` is required because MBPP (run via lm-eval-harness) uses HuggingFace's `code_eval` metric which executes model-generated code. The evalchemy benchmarks (GPQADiamond, MATH500, LiveCodeBench) do not require this variable as they handle code execution safely through internal guards.

## vLLM Backend (`lmms-eval`) & Multi-Node Setup

To run `lmms-eval` multimodal tasks with vLLM instead of the default HuggingFace adapter, pass `LMMS_BACKEND=vllm` with a venv that has `vllm` and the pinned `lmms-eval` installed:

```bash
LMMS_BACKEND=vllm \
VLLM_TENSOR_PARALLEL_SIZE=1 \
VLLM_ENFORCE_EAGER=1 \
elliot-eval schedule \
    --models Qwen/Qwen3.5-2B \
    --task-groups image-vqa \
    --venv-path /path/to/vllm-venv
```

### Supported `VLLM_*` environment variables

| Variable | Default | Description |
|---|---|---|
| `LMMS_BACKEND` | *(unset)* | Set to `vllm` to route `lmms-eval` tasks to `lmms_eval:vllm` (`VLLMAdapter`). |
| `LM_EVAL_BACKEND` | `hf` | Set to `vllm` to run `lm-eval-harness` with `--model vllm` (supports `VLLM_*` args and single-node GPU packing). |
| `VLLM_TENSOR_PARALLEL_SIZE` | `1` | Number of GPUs per vLLM engine instance (`tensor_parallel_size`). |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.9` | Fraction of GPU VRAM allocated to vLLM KV cache. |
| `VLLM_MAX_NUM_SEQS` | `512` | Maximum concurrent sequences in vLLM's scheduler. |
| `VLLM_MAX_MODEL_LEN` | *(unset)* | Optional context length cap (`max_model_len`). |
| `VLLM_MAX_NEW_TOKENS` | `16` | Passed to `lmms-eval`'s vLLM wrapper (`max(task_limit, model_limit)`), keeping per-task limits comparable to HF runs. |
| `VLLM_CHAT_TEMPLATE` | *(unset)* | Optional path to a custom Jinja chat template. |
| `VLLM_ENFORCE_EAGER` | `0` | Set to `1`/`true` to disable CUDA graphs / `torch.compile` (recommended on compute nodes without `nvcc`). |

### Full-node GPU packing (single node)

On exclusive/full-node partitions (e.g. JUPITER `booster`, 4 GPUs/node), when `VLLM_TENSOR_PARALLEL_SIZE` evenly divides `GPUS_PER_NODE`, `template.sbatch` automatically packs `GPUS_PER_NODE / VLLM_TENSOR_PARALLEL_SIZE` concurrent `lmms_eval:vllm` rows per array job (each pinned to its own `CUDA_VISIBLE_DEVICES` slice). Pass `--tasks-per-job` >= `GPUS_PER_NODE / VLLM_TENSOR_PARALLEL_SIZE` (e.g. `--tasks-per-job 4` with `GPUS_PER_NODE=4`, `VLLM_TENSOR_PARALLEL_SIZE=1`) to keep every GPU busy.

### Multi-node vLLM (`NODES > 1`)

For large models that span multiple nodes, set `NODES` and `VLLM_TENSOR_PARALLEL_SIZE = NODES * GPUS_PER_NODE` together with `--venv-path`:

```bash
LMMS_BACKEND=vllm \
NODES=2 GPUS_PER_NODE=4 VLLM_TENSOR_PARALLEL_SIZE=8 \
elliot-eval schedule \
    --models /path/to/large-vlm \
    --task-groups image-realworldqa \
    --venv-path /path/to/vllm-venv
```

`template.sbatch` launches `srun` + `python -m torch.distributed.run` across the allocated nodes (which `lmms-eval`'s vLLM wrapper automatically detects and runs with `distributed_executor_backend=external_launcher`). Multi-node vLLM requires `--venv-path` (container mode is unsupported).
