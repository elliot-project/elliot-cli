# Running evaluations

[First local run](../README.md#try-it-locally) · [Cluster setup](#run-on-a-cluster) · [Task groups](BENCHMARKS.md) · [Results](RESULTS.md)

## Installation

The [local quickstart](../README.md#try-it-locally) installs the CLI and text engine together.
For a cluster that already provides the engines, install just the CLI with [uv](https://docs.astral.sh/uv/).

> **Upgrading from `oellm-eval`?** Let queued and running jobs finish first.
> Their scripts reference files inside the old installation. Then run
> `uv tool uninstall oellm-eval` or, in a virtual environment, `uv pip uninstall oellm-eval`.
> For a virtual environment, run `uv pip install` with the Git URL below in that same environment.
> For a standalone tool, use the full command below.

```bash
uv tool install -p 3.12 git+https://github.com/elliot-project/elliot-eval.git
```

For later updates, run `uv tool upgrade elliot-eval`.

## Commands at a Glance

| Command | What it does |
|---|---|
| `elliot-eval schedule` | Expand models × tasks, pre-download models/datasets on the login node, generate and submit a SLURM array job (or run locally with `--local`) |
| `elliot-eval eval --config eval.yaml` | Same as `schedule`, driven by a YAML config file; CLI flags override the file |
| `elliot-eval collect <dir>` | Aggregate result JSONs into `eval_results.csv` + `.json` + `.md`; `--check` writes a re-schedulable CSV of missing jobs |
| `elliot-eval push <dir>` | Send collected results to the ELLIOT dashboard over HTTPS; also available as `collect --push` |
| `elliot-eval list-tasks` | Show every task group, its engine, task count, and n-shot settings |
| `elliot-eval compare <a> <b>` | Diff two collected results (files or run directories) per model × task × n-shot × metric |
| `elliot-eval doctor` | Diagnose the environment: cluster detection, env vars, HF cache, venv engines |

## Running Locally (without SLURM)

The `--local` flag lets you run evaluations directly on your machine without a cluster or Singularity container. It generates the same eval script and executes it with bash, injecting fake SLURM environment variables so all tasks run sequentially in a single process. This is useful for testing that tasks and models are correctly configured before submitting to a cluster.

Follow the [local example](../README.md#try-it-locally). By default each run writes to `./elliot-output/<run-directory>/results/`. The Pythia example writes to `./elliot-output/pythia-160m_<timestamp>/results/`.

lmms-eval tasks (image, video, audio) target MPS automatically on macOS; set
`LMMS_MODEL_ARGS` (for example `device=cpu,device_map=cpu`) to override the
device arguments on any host. See [docs/VENV.md](VENV.md).

For lm-eval, the job log includes the first prompt and target for each task.
Use `--log-samples` to save individual responses and scores. The job passes
`--log_samples` to lm-eval and lmms-eval, and `--save-details` to lighteval.
Evalchemy receives neither flag. Sample files can be large, so logging is
off by default.

**Air-gapped cluster nodes (no internet):** batch jobs set `HF_HUB_OFFLINE=1` and get `HF_HOME` from your cluster env. With `--local`, the CLI defaults `HF_HOME` to `~/.cache/huggingface` if unset and would otherwise allow Hub access—so on a compute node without network, export your real cache and offline flag before running, for example:

```bash
export HF_HOME=/path/to/your/shared/hf_cache   # e.g. $WORK/hf_cache on Leonardo
export HF_HUB_OFFLINE=1
elliot-eval schedule --local --venv-path .venv \
  --models EleutherAI/pythia-160m --tasks copa --n-shot 0 --limit 1
```

Unless you set `COMPUTE_HF_HUB_OFFLINE`, local runs inherit `HF_HUB_OFFLINE` from the shell when you schedule them.
SLURM jobs default to offline mode regardless of the login node's setting.
On clusters with internet access from compute nodes, set `COMPUTE_HF_HUB_OFFLINE=0`
in the environment or in `clusters.yaml` to allow downloads.

## Run on a cluster

On a supported login node, set `HF_HOME` to a shared cache that compute nodes can read.
On LUMI, members of project `465002530` can use its shared cache with
`export HF_HOME=/scratch/project_465002530/cache`.
ELLIOT detects the cluster and prepares the datasets before submitting a SLURM job array.
For Leonardo, see the [setup guide](LEONARDO.md).

### Supported clusters

Leonardo, LUMI, JURECA, Jupiter, Snellius, UFAL, and MareNostrum 5 — detected automatically from the login node's hostname (see [`elliot_eval/resources/clusters.yaml`](../elliot_eval/resources/clusters.yaml)). Any value there can be overridden by exporting the environment variable before scheduling.

```bash
# Run evaluations using a task group
elliot-eval schedule \
    --models "EleutherAI/pythia-160m" \
    --task-groups "open-sci-0.01"

# Image evaluation (requires venv with lmms-eval)
elliot-eval schedule \
    --models "llava-hf/llava-1.5-7b-hf" \
    --task-groups "image-vqa" \
    --venv-path /path/to/.venv
```

Use the [environment guide](VENV.md) for multimodal models. The cluster containers do not include lmms-eval.

### JURECA/JSC Specifics

Due to limited space in `$HOME` on JSC clusters, set these environment variables:

```bash
export UV_CACHE_DIR="/p/project1/<project>/$USER/.cache/uv-cache"
export UV_INSTALL_DIR="/p/project1/<project>/$USER/.local"
export UV_PYTHON_INSTALL_DIR="/p/project1/<project>/$USER/.local/share/uv/python"
export UV_TOOL_DIR="/p/project1/<project>/$USER/.cache/uv-tool-cache"
```

### UFAL Specifics

Due to limited space in `$HOME` on UFAL cluster, set these environment variables for your personal copies of tools and models:

```bash
basedir="/lnet/troja/tmp/$USER"
export UV_CACHE_DIR="$basedir/cache/uv-cache"
export UV_INSTALL_DIR="$basedir/local"
export UV_PYTHON_INSTALL_DIR="$basedir/local/share/uv/python"
export UV_TOOL_DIR="$basedir/cache/uv-tool-cache"
export HF_HOME="$basedir/cache/huggingface"
```

Then, please install the virtual environment that is compatible with UFAL cluster as follows:
```bash
# Separate engine environment. Keep the CLI on Python 3.12.
uv venv --python 3.11
uv pip install -r requirements-venv-ufal.txt --no-deps
```

To run an evaluation, you **MUST** include the `--venv-path <installed_venv_path>`, as the UFAL cluster does not support containers (for now, Jun 23 2026), for example:
```bash
elliot-eval schedule \
    --models "EleutherAI/pythia-160m" \
    --tasks "gsm8k" \
    --n-shot 0 \
    --venv-path /path/to/.venv
```

## ⚠️ Dataset Pre-Download Warning

**Datasets are only automatically pre-downloaded for tasks defined in [`task-groups.yaml`](../elliot_eval/resources/task-groups.yaml).**

If you use custom tasks via `--tasks` that are not in the task groups registry, the CLI will attempt to look them up but **cannot guarantee the datasets will be cached**. This may cause failures on compute nodes that don't have network access.

**Recommendation:** Use `--task-groups` when possible, or ensure your custom task datasets are already cached in `$HF_HOME` before scheduling.

## SLURM Overrides

Override cluster defaults (partition, account, time limit, memory, etc.) with `--slurm-template-var` (JSON object). Provide `SLURM_MEM` to request an exact host memory amount, otherwise falls back to a default of `96G`.

```bash
# Use a different partition (e.g. dev-g on LUMI when small-g is crowded)
elliot-eval schedule --models "model-name" --task-groups "open-sci-0.01" \
  --slurm-template-var '{"PARTITION":"dev-g"}'

# Multiple overrides: partition, account, time limit, GPUs, exact RAM
elliot-eval schedule --models "model-name" --task-groups "open-sci-0.01" \
  --slurm-template-var '{"PARTITION":"dev-g","ACCOUNT":"myproject","TIME":"02:00:00","GPUS_PER_NODE":2,"SLURM_MEM":"96G"}'
```

Use exact env var names: `PARTITION`, `ACCOUNT`, `GPUS_PER_NODE`, `SLURM_MEM`. `TIME` (HH:MM:SS) overrides the time limit.

## Model revisions

For lm-eval, evalchemy and lighteval, put `revision=` immediately after the
Hugging Face model it belongs to. Other engines need a local checkpoint folder.
This example runs two models. Only Pythia-70M uses the `step3000` checkpoint.

```bash
elliot-eval schedule --local --venv-path .venv \
  --models "EleutherAI/pythia-70m,revision=step3000,EleutherAI/pythia-160m" \
  --tasks copa --n-shot 0 --limit 2
```

To compare checkpoints, repeat the model ID with a different revision.
`collect` keeps the revision in the model name so each checkpoint has its own score.
Keep each lighteval result directory intact. Its `lighteval_job.tsv` records
whether you explicitly requested `revision=main` or used the model's default.

## CSV-Based Scheduling

For full control, provide a CSV file with columns: `model_path`, `task_path`, `n_shot`, and optionally `eval_suite` (one of `lm_eval` — the default, `lighteval`, `lmms_eval`, `evalchemy`, `judgearena`, or a contrib suite name). For `lmms_eval` rows you can name the lmms-eval class after a colon, such as `lmms_eval:qwen3_vl`; without one it is detected from the model:

```bash
elliot-eval schedule --eval-csv-path custom_evals.csv
```

Quote the entire model field when it contains a comma.

```csv
model_path,task_path,n_shot,eval_suite
"EleutherAI/pythia-70m,revision=step3000",copa,0,lm_eval
```

The job reads `jobs.tsv` so model options stay in one field. Keep `jobs.csv`
for `collect --check`. Avoid tabs, embedded quotes and line breaks in all
fields, and commas in task and suite names.

## LLM Judge benchmarks (JudgeArena)

Packaged judge tasks use JudgeArena automatically. For a hosted judge,
make the provider's API key available to the job and check that the compute
node can reach the provider. The example below uses paid OpenRouter inference.
Export `OPENROUTER_API_KEY` before scheduling and make sure the job inherits it.

```bash
elliot-eval schedule \
  --models /path/to/model \
  --tasks arena-hard-v2.0 \
  --n-shot 0 \
  --judgearena-kwargs '{"judge.model":"OpenRouter/google/gemma-4-31b-it"}'
```

Use `--task-groups elo-en`, `elo-eu`, or `elo-multilingual` to schedule the
language-specific ELO tasks. The standalone `-ja` task variants are not
registered.

Pass JudgeArena runtime settings such as the judge model through
`--judgearena-kwargs`. Use `--limit` to set the number of instructions. Local
task files, prompt overrides, and `meta-eval-*` tasks are not supported.

The selected venv or container must include the `judgearena` command (of the
cluster images, Leonardo, LUMI and CI include it). Use
`--download-only` to download each selected task into the shared
`JUDGEARENA_DATA` and `HF_HOME` directories before a cluster run. Even with
cached data, hosted judges need network access at scoring time.

```bash
elliot-eval schedule \
  --models /path/to/model \
  --task-groups judgearena \
  --download-only
```

`elliot-eval collect` reads `run-metadata.v1.json` and adds its numeric metrics to
the result CSV. It leaves JudgeArena's reports and annotations unchanged.

## Lighteval Batch Size

For lighteval runs, generated jobs default to `batch_size=1` for local runs and
`batch_size=32` for non-local (SLURM/cluster) runs. This reduces the risk of
out-of-memory failures where lighteval's auto batch-size detection can be
overly optimistic for multiple-choice loglikelihood tasks. You can still
override these defaults:

```bash
# Set an explicit batch size (overrides the local/cluster default)
BATCH_SIZE=8 elliot-eval schedule \
  --models "model-name" \
  --task-groups "belebele-eu-cf" \
  --venv-path /path/to/.venv
```

If you need full manual control over all model args, set `MODEL_ARGS`,
for example:

```bash
MODEL_ARGS='batch_size=8' elliot-eval schedule \
  --models "model-name" --task-groups "belebele-eu-cf" --venv-path /path/to/.venv
```

### Long generations (`gpqa-diamond`)

These tasks generate up to 32768 tokens per sample, and `lighteval accelerate`
keeps a float32 score vector the size of the vocabulary for every generated
token of every sequence in the batch. At 32k tokens that is ~20 GB per
sequence for a 150k-token vocabulary (Qwen, Llama 3), plus ~5 GB of KV cache
for a 7-8B model, on top of the weights. Reasoning models write that much: with
Qwen3-8B, `batch_size=8` ran out of memory on a 256 GB MI325X, so the default
`batch_size=32` does not fit either. Schedule the group on its own with a batch
size that fits, for example:

```bash
# 64 GB GPU (one LUMI MI250X GCD): Qwen2.5-7B-Instruct completed both languages
BATCH_SIZE=1 elliot-eval schedule --models "model-name" --task-groups "gpqa-diamond"
# 256 GB GPU (MI325X): Qwen3-8B completed 40 Finnish questions
BATCH_SIZE=4 elliot-eval schedule --models "model-name" --task-groups "gpqa-diamond"
```

Expect hours per language: a batch runs until its longest sample stops, so one
long answer holds up the whole batch. With `BATCH_SIZE=1` on one MI250X GCD,
Qwen2.5-7B-Instruct took 1.5 h for English and 2.8 h for Finnish.

## lm-eval Tasks per Call

Within one array job, lm-eval tasks that share a model and shot count are run by a single `lm_eval` call, so the model is loaded once instead of once per task. A call holds at most 8 tasks; if one of them fails, the whole call fails and all its tasks are reported as failed (`collect --check` lists them). Change the cap with `--tasks-per-job` (or `tasks_per_job:` in a `--config` file); `--tasks-per-job 1` runs one call per task. Other suites always run one task per call.

## Thinking Mode and Chat Template Settings

`--chat-template-args` passes settings to the model's chat template, under the model's own names, and turns the chat template on. It works for lm-eval tasks only. `--gen-kwargs` passes generation settings to lm-eval and lmms-eval.

```bash
elliot-eval schedule --models "Qwen/Qwen3-8B" --tasks gsm8k --n-shot 0 \
  --chat-template-args "enable_thinking=true" \
  --gen-kwargs '{"until": ["<|im_end|>"], "max_gen_toks": 8192}'
elliot-eval schedule --models "openai/gpt-oss-20b" --tasks gsm8k --n-shot 0 \
  --chat-template-args "reasoning_effort=high" \
  --gen-kwargs '{"until": ["<|return|>"], "max_gen_toks": 8192}'
```

The reasoning text is cut off before scoring: at `</think>`, or for gpt-oss at its `<|message|>` token. Thinking needs a much larger output limit than most task defaults, and a task's stop sequences (often a blank line) also stop generation inside the reasoning, so set `until` and `max_gen_toks` with `--gen-kwargs`. Without them the reasoning is usually cut off before the answer and then scored as the answer, so `schedule` warns when thinking is on and `max_gen_toks` isn't set. With thinking on, lm-eval stops with an error on multiple-choice tasks, so schedule those without it. lmms-eval reads `--gen-kwargs` only as key=value pairs, such as `max_new_tokens=64`. lmms-eval, lighteval and the other suites refuse `--chat-template-args`. lmms-eval runs Qwen3-VL and Qwen3.5-family models (Qwen3.5, Qwen3.6, Qwen3.8) without thinking, because its tasks allow only short answers and with thinking on most answers would be cut off mid-thought. To turn thinking on there, set `LMMS_MODEL_ARGS=enable_thinking=True` and raise `max_new_tokens` with `--gen-kwargs`. Qwen3-VL Thinking models always think, so they need the same two settings. Collect records the settings for each result, and the dashboard shows each setting as its own variant of the model.

## Quantized Evaluation & Per-Row Timeouts

```bash
# bitsandbytes 4-bit / 8-bit loading (lm-eval, lmms-eval, evalchemy; flags are mutually exclusive)
elliot-eval schedule --models "model-name" --task-groups "open-sci-0.01" --load-in-4bit

# Bound each evaluation row's wall clock: a hung engine fails one row (exit 124)
# instead of consuming the whole job slice. Run collect --check to list missing jobs.
# An lm_eval call that runs several tasks gets ROW_TIMEOUT once per task.
ROW_TIMEOUT=30m elliot-eval schedule --models "model-name" --task-groups "open-sci-0.01"
```

Quantization is recorded in the run's provenance. Rows on engines that cannot
honor it run at full precision — the scheduler lists them at submission time.
`collect` keeps 4-bit, 8-bit and full-precision scores of a task as separate rows.

### Workaround for `acc_norm` tasks

> [!WARNING]
> There is currently an upstream `lighteval` issue affecting tasks that use the
> `acc_norm` metric. `LogProbTokenNorm` may raise an `IndexError` when
> `choices_tokens` is shorter than `choices_logprob`.
>
> Until the upstream fix is available, manually apply the change proposed in
> [huggingface/lighteval#1171](https://github.com/huggingface/lighteval/pull/1171)
> to `src/lighteval/metrics/normalizations.py` in your local `lighteval`
> installation.
>
> When using the patched local installation, pass `--venv-path .venv` (or the
> path to your patched virtual environment) so that the modified `lighteval`
> installation is used.
>
> See [huggingface/lighteval#1170](https://github.com/huggingface/lighteval/issues/1170)
> for details about the bug and [OpenEuroLLM/oellm-eval#60](https://github.com/OpenEuroLLM/oellm-eval/pull/60)
> for the previously documented workaround.

## Environment Diagnostics

`schedule` verifies before submission that the chosen runtime (venv or container) can actually run the scheduled suites — missing engines, missing suite env vars (e.g. `AUDIOBENCH_DIR`), and version-pinned groups on the wrong engine (`dclm-core-22` needs `lm-eval==0.4.9.2`, also as part of `all`) are rejected with an actionable message instead of failing hours later on a compute node. Bypass with `--skip-checks`.

Run the same checks standalone at any time:

```bash
# Full report: cluster detection, env vars, HF cache, SLURM binaries, venv engines
elliot-eval doctor --venv-path /path/to/.venv

# Treat the engines these groups need as required (exit 1 if missing)
elliot-eval doctor --venv-path /path/to/.venv --task-groups "image-vqa,open-sci-0.01"
```

## CLI Options

```bash
elliot-eval schedule --help
elliot-eval --version   # version, install commit and harness versions, for bug reports
```

## Development

```bash
git clone https://github.com/elliot-project/elliot-eval.git
cd elliot-eval
uv sync --extra dev

# Run all unit tests
uv run --extra dev pytest tests/ -v

# Download-only mode for testing
uv run elliot-eval schedule --models "EleutherAI/pythia-160m" --task-groups "open-sci-0.01" --download-only
```

## Contributing Custom Benchmarks

There are three paths for adding benchmarks:

1. **Benchmark already in lm-eval / lighteval / lmms-eval** -- add a YAML entry to [`task-groups.yaml`](../elliot_eval/resources/task-groups.yaml)
2. **Custom lm-eval task, no plugin** -- a task YAML plus optional prompt helpers in [`custom_lm_eval_tasks/`](../elliot_eval/resources/custom_lm_eval_tasks/); TabFact and TimeSeriesExam are the reference implementations
3. **Fully custom benchmark** -- drop a contrib plugin into [`elliot_eval/contrib/`](../elliot_eval/contrib/)

See the [Contributing Guide](../elliot_eval/contrib/CONTRIBUTING.md) for step-by-step instructions.

## Deploying Containers

Containers are deployed manually since [PR #46](https://github.com/elliot-project/elliot-eval/pull/46). To build and deploy, select "Run workflow" in [Actions](https://github.com/elliot-project/elliot-eval/actions/workflows/build-and-push-apptainer.yml).
