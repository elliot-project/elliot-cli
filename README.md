# ELLIOT Eval

**ELLIOT Eval** is an open-source platform for evaluating language and multimodal models at scale, from local machines to HPC clusters. It provides unified evaluation orchestration, multilingual benchmarks, automatic dataset preparation, SLURM scheduling and reproducible results.

The benchmarks run on [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness), [lighteval](https://github.com/huggingface/lighteval) and [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), and a plugin system lets you add your own.

## Features

- **Schedule evaluations** on multiple models and tasks: `elliot-eval schedule`
- **Collect results** and check for missing evaluations: `elliot-eval collect`
- **Results dashboard**: send results from any cluster to one shared web dashboard: `elliot-eval collect --push`
- **Diagnose your environment** (cluster vars, HF cache, venv engines): `elliot-eval doctor`
- **Task groups** for pre-defined evaluation suites with automatic dataset pre-downloading
- **Multi-cluster support** with auto-detection (Leonardo, LUMI, JURECA, Jupiter, Snellius, UFAL, MareNostrum 5)
- **Image evaluation** via lmms-eval (VQAv2, MMBench, MMMU, ChartQA, DocVQA, TextVQA, OCRBench, OCRBench v2, MathVista, MathVision, MMStar, AI2D, RealWorldQA, MME, MME-RealWorld, SEED-Bench)
- **Video evaluation** via lmms-eval (VideoMMMU, EgoSchema, VideoMME, ActivityNet-QA, LongVideoBench)
- **Audio evaluation** via lmms-eval (LibriSpeech, FLEURS, GigaSpeech, TED-LIUM, WenetSpeech, CoVoST2, VocalSound, MuChoMusic)
- **Tabular & time-series evaluation** via custom lm-eval tasks (TabFact, TimeSeriesExam)
- **Plugin system** for contributing custom benchmarks without touching core code
- **Automatic building and deployment of containers**

## Results Dashboard

`elliot-eval collect --push` sends results from the login node to the [ELLIOT dashboard](https://test.openml.org/elliot-dashboard/), so results from all clusters end up in one place.

<p align="center">
  <img src="docs/images/dashboard-leaderboard.png" alt="Dashboard home page: the best model for text, languages, images, video and audio, and the text models ranked by their average score" width="100%">
</p>
<p align="center"><sub>Home page with the ranking per modality</sub></p>

<p align="center">
  <img src="docs/images/dashboard-flow.svg" alt="How results reach the dashboard: evaluations run on offline compute nodes, the login node runs elliot-eval collect --push, and the results travel over HTTPS with a personal token to the dashboard, which checks and stores them" width="100%">
</p>

Setup: [Publishing Results to the Dashboard](#publishing-results-to-the-dashboard).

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

## Quick Start

**Prerequisites:**
- Install [uv](https://docs.astral.sh/uv/#installation)
- Set the `HF_HOME` environment variable to point to your HuggingFace cache directory (e.g. `export HF_HOME="/path/to/your/hf_home"`, on LUMI use the shared project cache `/scratch/project_465002530/cache`). This is where models and datasets will be cached. Compute nodes typically have no internet access, so all assets must be pre-downloaded into this directory.

If you already use `oellm-eval`, [uninstall the old package first](#installation).

```bash
uv tool install -p 3.12 git+https://github.com/elliot-project/elliot-cli.git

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

This will automatically:
- Detect your current HPC cluster (Leonardo, LUMI, JURECA, Jupiter, Snellius, UFAL, or MareNostrum 5)
- Download and cache the specified models
- Pre-download datasets for known tasks (see warning below)
- Generate and submit a SLURM job array with appropriate cluster-specific resources and using containers built for this cluster

For custom environments instead of containers, pass `--venv-path` (see [docs/VENV.md](docs/VENV.md)).

## Task Groups

Task groups are pre-defined evaluation suites in [`task-groups.yaml`](elliot_eval/resources/task-groups.yaml). Each group specifies tasks, their n-shot settings, and HuggingFace dataset mappings.

### Text & Multilingual

| Group | Description | Engine |
|---|---|---|
| `open-sci-0.01` | COPA, MMLU, HellaSwag, ARC, etc. | lm-eval |
| `crows-pairs` | CrowS-Pairs social bias benchmark (English, 0-shot, `pct_stereotype`) | lm-eval |
| `toxigen` | ToxiGen hate speech detection benchmark (English, 0-shot, accuracy) | lm-eval |
| `bpb-corpus` | Bits-per-byte on held-out text (WikiText-2, 0-shot, `bits_per_byte`, lower is better). For your own text, see [docs/TASKS.md](docs/TASKS.md#bits-per-byte-on-your-own-text) | lm-eval |
| `bpb-flores-eu` | Bits-per-byte on FLORES-200 devtest in the 36 OpenEuroLLM target languages (0-shot, lower is better). Each source article's sentences are scored as one document. `facebook/flores` is gated, so the HF token needs access | lm-eval |
| `bpb-mc-en` | Bits-per-byte of the gold answer on English multiple-choice tasks (ARC-Easy/Challenge, HellaSwag, OpenBookQA, PIQA, Social IQa, Winogrande; 5-shot, lower is better) | lm-eval |
| `belebele-eu-5-shot` | Belebele in 23 European languages | lm-eval |
| `flores-200-eu-to-eng` | EU to English translation | lighteval |
| `flores-200-eng-to-eu` | English to EU translation | lighteval |
| `global-mmlu-eu` | Global MMLU in EU languages | lm-eval |
| `mmlu-prox-eu` | MMLU-ProX EU subset (5-shot CoT) | lm-eval |
| `mgsm-eu` | Multilingual GSM8K | lm-eval |
| `global-mgsm-eu` | Global-MGSM grade-school math (EU languages) | lm-eval |
| `polymath-eu-low` / `-medium` / `-high` / `-top` | PolyMath EU math reasoning, one group per difficulty tier | lm-eval |
| `xcsqa-eu` | X-CSQA commonsense QA (8 EU languages) | lm-eval |
| `generic-multilingual` | XWinograd, XCOPA, XStoryCloze | lm-eval |
| `include` | INCLUDE benchmarks (44 languages) | lm-eval |
| `gpqa-diamond` | GPQA Diamond, generative 0-shot pass@1, in English (gated `Idavidrein/gpqa`, the HF token needs access) and Finnish (`LumiOpen/GPQA-FI`); needs a small `BATCH_SIZE`, see [Long generations](#long-generations-gpqa-diamond) | lighteval |
| `judgearena`, `elo-en`, `elo-eu`, `elo-multilingual`, `judgearena-*` | LLM-judge benchmarks (Arena-Hard, AlpacaEval, MT-Bench, fluency, ELO), see [LLM Judge benchmarks](#llm-judge-benchmarks-judgearena) | JudgeArena |

Super groups: `oellm-multilingual` (all multilingual benchmarks combined) and
`multilingual-oellm-eu` (every multilingual benchmark restricted to the 36
OpenEuroLLM target languages: the 24 official EU languages, Catalan, Basque,
Galician, the candidate-member languages, Icelandic and Norwegian; 401 tasks
across both engines). Russian, Hebrew, Armenian, Azerbaijani and Belarusian
were dropped from `global-mmlu-eu` and `include` to make this possible, so no
task group reaches them any more.

### Image

| Group | Benchmark | Engine |
|---|---|---|
| `image-vqa` | All 8 benchmarks combined | lmms-eval |
| `image-vqav2` | VQAv2 | lmms-eval |
| `image-mmbench` | MMBench | lmms-eval |
| `image-mmmu` | MMMU | lmms-eval |
| `image-chartqa` | ChartQA | lmms-eval |
| `image-docvqa` | DocVQA | lmms-eval |
| `image-textvqa` | TextVQA | lmms-eval |
| `image-ocrbench` | OCRBench | lmms-eval |
| `image-ocrbench-v2` | OCRBench v2 | lmms-eval |
| `image-mathvista` | MathVista (CoT / format / solution leaves — needs GPT judge) | lmms-eval |
| `image-mathvision` | MathVision (test split) | lmms-eval |
| `image-mme` | MME (perception + cognition) | lmms-eval |
| `image-mme-realworld` | MME-RealWorld (EN) | lmms-eval |
| `image-mmstar` | MMStar | lmms-eval |
| `image-ai2d` | AI2D (diagram QA) | lmms-eval |
| `image-realworldqa` | RealWorldQA | lmms-eval |
| `image-seedbench` | SEED-Bench (image split) | lmms-eval |
| `image-gqa` | GQA (testdev balanced; the dataset repo is 30 GB) | lmms-eval |
| `image-scienceqa` | ScienceQA (questions with an image) | lmms-eval |
| `image-mmmu-pro` | MMMU-Pro (standard 10-option + vision-only) | lmms-eval |
| `image-infovqa` | InfographicVQA (validation) | lmms-eval |
| `image-pope` | POPE (object hallucination, F1) | lmms-eval |
| `image-omnidocbench` | OmniDocBench (document-to-markdown parsing: text edit, table TEDS, formula edit) | lmms-eval |
| `image-countbench` | CountBench (object counting, only a bare number counts as an answer) | lmms-eval |
| `image-pixmo-count` | PixMo-Count (object counting, test split) | lmms-eval |

### Video

| Group | Benchmark | Engine |
|---|---|---|
| `video-understanding` | All 5 benchmarks combined | lmms-eval |
| `video-videommmu` | VideoMMMU (perception / comprehension / adaptation leaves) | lmms-eval |
| `video-egoschema` | EgoSchema (long-form egocentric QA) | lmms-eval |
| `video-videomme` | Video-MME (11s-1h clips) | lmms-eval |
| `video-activitynet-qa` | ActivityNet-QA (requires GPT API) | lmms-eval |
| `video-longvideobench` | LongVideoBench (cross-segment reasoning) | lmms-eval |
| `video-worldsense` | WorldSense (videos with sound, needs an [omni model](docs/VENV.md#newer-qwen-models); the dataset repo is 47 GB) | lmms-eval |
| `video-worldsense-subtitle` | WorldSense with subtitles/transcriptions in the prompt (works with vision-only VLMs too; same 47 GB dataset) | lmms-eval |
| `video-daily-omni` | Daily-Omni (audio-visual temporal reasoning MCQ, needs an [omni model](docs/VENV.md#newer-qwen-models); 3.9 GB) | lmms-eval (custom) |

The lmms-eval adapter class (`llava_hf`, `llava_onevision`, `qwen2_5_vl`, etc.) is auto-detected from the model. For Qwen models the model type in the checkpoint's `config.json` decides, because the name doesn't always tell: Qwen3.6 and Qwen3.8-27B are Qwen3.5 models, while Qwen3.8-Flash-Next is a Qwen4 one. A Qwen family that lmms-eval has no class for, such as Qwen4, is refused at schedule time, and so are text-only Qwen models; if your lmms-eval has a class for it, name the class in a [jobs CSV](#csv-based-scheduling). Other models, and Qwen models whose config can't be read, are matched by name. Qwen3-VL and newer Qwen models need a venv of their own, see [docs/VENV.md](docs/VENV.md#newer-qwen-models). Video (like image and audio) tasks run through **lmms-eval, which is not included in the cluster containers or any pip extra** — set up the general venv as described in [docs/VENV.md](docs/VENV.md) and pass `--venv-path`.

### Audio

| Group | Benchmark | Engine |
|---|---|---|
| `audio-understanding` | Curated suite: 8 leaf tasks, no judge-model dependency | lmms-eval |
| `audio-librispeech` | LibriSpeech ASR (WER on test-clean) | lmms-eval |
| `audio-common-voice-15` | Common Voice 15 (en, fr, zh-CN) | lmms-eval |
| `audio-gigaspeech` | GigaSpeech large-scale ASR | lmms-eval |
| `audio-tedlium` | TED-LIUM v3 ASR | lmms-eval |
| `audio-wenet-speech` | WenetSpeech Chinese ASR (MER) | lmms-eval |
| `audio-covost2` | CoVoST2 en→zh speech translation (BLEU) | lmms-eval |
| `audio-fleurs` | FLEURS multilingual speech | lmms-eval |
| `audio-voxpopuli`, `audio-ami`, `audio-people-speech` | Additional ASR corpora | lmms-eval |
| `audio-open-asr` | Open ASR Leaderboard sets: Earnings-22, GigaSpeech, SPGISpeech, Common Voice (the dataset repo is 25 GB) | lmms-eval |
| `audio-vocalsound` | Non-speech vocalisation classification | lmms-eval |
| `audio-muchomusic` | Music understanding MCQ | lmms-eval |
| `audio-mmau` | MMAU (test-mini) audio understanding and reasoning MCQ | lmms-eval |
| `audio-mmar` | MMAR deep audio reasoning MCQ | lmms-eval |
| `audio-voicebench-no-judge` | VoiceBench parts scored without a judge: OpenBookQA, MMSU, AdvBench | lmms-eval |
| `audio-air-bench-chat` | AIR-Bench chat (requires GPT judge) | lmms-eval |
| `audio-air-bench-foundation` | AIR-Bench foundation MCQ | lmms-eval |
| `audio-alpaca-audio`, `audio-openhermes`, `audio-wavcaps` | Instruction / captioning (GPT judge) | lmms-eval |
| `audio-clotho-aqa`, `audio-cn-college-listen-mcq`, `audio-dream-tts-mcq`, `audio-voicebench`, `audio-step2-paralinguistic` | QA / MCQ / paralinguistic probes | lmms-eval |

Audio tasks also run through lmms-eval — use the general venv from [docs/VENV.md](docs/VENV.md) (the `[audio]` extra adds the audio decoding helpers, but lmms-eval itself must be installed per that guide). Judge-model groups (AIR-Bench chat, Alpaca-Audio, OpenHermes, WavCaps) need `OPENAI_API_KEY` on the compute node — scheduling refuses without it unless you pass `--allow-missing-judge`. The HPC Singularity image must include `ffmpeg` for non-WAV decode.

### Tabular & Time Series

| Group | Benchmark | Engine |
|---|---|---|
| `tabular-tabfact` | TabFact — is a statement entailed or refuted by a Wikipedia table (few-shot from the train split) | lm-eval (custom task) |
| `timeseries-tsexam` | TimeSeriesExam — MCQ time-series understanding: trend, seasonality, anomalies, causality (strictly 0-shot) | lm-eval (custom task) |

Both are custom lm-eval task definitions shipped in [`custom_lm_eval_tasks/`](elliot_eval/resources/custom_lm_eval_tasks/) — no plugin needed; see path 2 in the [Contributing Guide](elliot_eval/contrib/CONTRIBUTING.md). TabFact's dataset is script-based, so schedule it with `--trust-remote-code`.

### Custom Benchmarks (contrib)

Community-contributed benchmarks that run outside the standard evaluation engines. See the [contrib registry](elliot_eval/contrib/README.md) for the full list.

```bash
# Run all 8 image benchmarks
elliot-eval schedule \
    --models "llava-hf/llava-1.5-7b-hf" \
    --task-groups "image-vqa" \
    --venv-path /path/to/.venv

# Run all 5 video benchmarks
elliot-eval schedule \
    --models "lmms-lab/llava-onevision-7b" \
    --task-groups "video-understanding" \
    --venv-path /path/to/.venv

# Mix image and text benchmarks in one submission
elliot-eval schedule \
    --models "llava-hf/llava-1.5-7b-hf" \
    --task-groups "image-mmbench,open-sci-0.01" \
    --venv-path /path/to/.venv

# Tabular + time-series benchmarks (custom lm-eval tasks)
elliot-eval schedule \
    --models "meta-llama/Llama-3.1-8B-Instruct" \
    --task-groups "tabular-tabfact,timeseries-tsexam" \
    --venv-path /path/to/.venv --trust-remote-code

# Use multiple task groups or a super group
elliot-eval schedule --models "model-name" --task-groups "belebele-eu-5-shot,global-mmlu-eu"
elliot-eval schedule --models "model-name" --task-groups "oellm-multilingual"
```

### Filtering by language

Scope a task group (or super group) to one or more languages by attaching a
`[...]` bracket to its name. Languages use canonical
[`lang_Script`](https://en.wikipedia.org/wiki/IETF_language_tag) codes (e.g.
`deu_Latn`, `fra_Latn`); codes inside a bracket may be separated by `,` or `|`.

```bash
# The applicable subset of the multilingual super group for one language —
# the simplest way to evaluate a monolingual model on its language across
# every multilingual benchmark (FLORES, Belebele, Global-MMLU, INCLUDE, MGSM,
# …), spanning both lm-eval-harness and lighteval.
elliot-eval schedule --models "my-model" --task-groups "oellm-multilingual[deu_Latn]"

# Every benchmark in the registry for one language. `all` is an auto-generated
# super group (always spans every task group, no hand-maintenance) — use it for
# the complete per-language set rather than the curated `oellm-multilingual`.
elliot-eval schedule --models "my-model" --task-groups "all[deu_Latn]"

# A single benchmark, scoped to German.
elliot-eval schedule --models "my-model" --task-groups "sib200-eu[deu_Latn]"

# Multiple languages inside one bracket.
elliot-eval schedule --models "my-model" --task-groups "sib200-eu[fra_Latn|deu_Latn]"

# Different languages per benchmark in one run — French SIB-200 *and* German FLORES.
elliot-eval schedule --models "my-model" \
    --task-groups "sib200-eu[fra_Latn],flores-200-eu-to-eng[deu_Latn]"

# No bracket: the group is unchanged — all of its languages.
elliot-eval schedule --models "my-model" --task-groups "sib200-eu"
```

Each task's language is derived in code from the `{lang}` value of a
`valid_langs` template, or the task's `subset` for explicitly-listed
multilingual groups (see [docs/TASKS.md](docs/TASKS.md)). No per-task tagging is
needed — adding a benchmark with a `valid_langs` template makes its languages
filterable automatically.

Notes:

- Use the precise canonical `lang_Scri` code (e.g. `deu_Latn`). Looser
  spellings such as `de` or `german` are rejected; if you pass one, the error
  names the canonical code to use instead.
- An **unknown** code (typo) errors and lists the valid codes.
- A bracket that matches **no task** in its group (e.g.
  `flores-200-eu-to-eng[ukr_Cyrl]`, since FLORES-EU has no Ukrainian) errors
  rather than silently scheduling nothing.
- When a bracket lists several languages and only **some** are present in the
  group, it keeps the matches and warns about the rest. Some languages simply
  lack certain benchmarks (e.g. Italian/Portuguese have no MGSM), so a super
  group bracket transparently omits the missing ones.

## Running Locally (without SLURM)

The `--local` flag lets you run evaluations directly on your machine without a cluster or Singularity container. It generates the same eval script and executes it with bash, injecting fake SLURM environment variables so all tasks run sequentially in a single process. This is useful for testing that tasks and models are correctly configured before submitting to a cluster.

```bash
# 1. Add eval dependencies to the project venv
uv pip install "lm-eval==0.4.12" torch transformers accelerate "datasets<4.0.0"

# 2. Run evaluations locally — useful for smoke-testing with a small sample
elliot-eval schedule \
    --models "EleutherAI/pythia-160m" \
    --tasks "gsm8k" \
    --n-shot 0 \
    --venv-path .venv \
    --local \
    --limit 1
```

Results are written to `./elliot-output/pythia-160m_<timestamp>/results/`.

lmms-eval tasks (image, video, audio) target MPS automatically on macOS; set
`LMMS_MODEL_ARGS` (for example `device=cpu,device_map=cpu`) to override the
device arguments on any host. See [docs/VENV.md](docs/VENV.md).

lm-eval-harness runs always pass `--write_out`, so the job log includes the prompt and gold target for the first sample of each task. To also save every sample, pass `--log-samples`. That writes `samples_*.jsonl` for lm-eval-harness and passes `--save-details` to lighteval. It is off by default because those files are large. evalchemy does not get the flag, because its benchmarks crash on it. Most of them (not HumanEval or LiveCodeBench) keep every question and model output in their results file anyway. lmms-eval does not get it either.

**Air-gapped cluster nodes (no internet):** batch jobs set `HF_HUB_OFFLINE=1` and get `HF_HOME` from your cluster env. With `--local`, the CLI defaults `HF_HOME` to `~/.cache/huggingface` if unset and would otherwise allow Hub access—so on a compute node without network, export your real cache and offline flag before running, for example:

```bash
export HF_HOME=/path/to/your/shared/hf_cache   # e.g. $WORK/hf_cache on Leonardo
export HF_HUB_OFFLINE=1
elliot-eval schedule ... --venv-path .venv --local
```

With `--local`, the `HF_HUB_OFFLINE` value is read when you invoke `elliot-eval` and baked into the generated script. SLURM jobs ignore the submitting shell's `HF_HUB_OFFLINE` (a login node often needs `0` to pre-download) and run offline; set `COMPUTE_HF_HUB_OFFLINE=0` (env or `clusters.yaml`) for clusters whose compute nodes do have internet.

## Publishing Results to the Dashboard

`push` sends the `eval_results.json` written by `collect` to the
[ELLIOT dashboard](https://test.openml.org/elliot-dashboard/)
over HTTPS from the login node. Ask the dashboard maintainers (ELLIOT WP4) for
a personal token, then:

```bash
mkdir -p ~/.config/elliot-eval && chmod 700 ~/.config/elliot-eval
echo '<token>' > ~/.config/elliot-eval/dash_token && chmod 600 ~/.config/elliot-eval/dash_token
export ELLIOT_DASH_URL=https://<host>/elliot-dashboard

elliot-eval collect <run_dir> --push   # collect and push in one step
elliot-eval push eval_results.json     # push a file collected earlier
```

Pushing the same results twice is harmless, and a failed push never fails
`collect`. Alternatives to the default token file: `--token-file`,
`$ELLIOT_DASH_TOKEN_FILE`, `$ELLIOT_DASH_TOKEN`.

<p align="center">
  <img src="docs/images/dashboard-overview.png" alt="Dashboard models page: one score per model and modality, with the best in each column marked" width="100%">
</p>
<p align="center"><sub>Models page</sub></p>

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

## LLM Judge benchmarks (JudgeArena)

LLM judge benchmarks are available through JudgeArena. Packaged tasks are
registered in `task-groups.yaml`, so they use the JudgeArena runner
automatically:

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
`JUDGEARENA_DATA` and `HF_HOME` directories before an offline cluster run:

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
# instead of consuming the whole job slice; `collect --check` re-schedules just that row.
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

## ⚠️ Dataset Pre-Download Warning

**Datasets are only automatically pre-downloaded for tasks defined in [`task-groups.yaml`](elliot_eval/resources/task-groups.yaml).**

If you use custom tasks via `--tasks` that are not in the task groups registry, the CLI will attempt to look them up but **cannot guarantee the datasets will be cached**. This may cause failures on compute nodes that don't have network access.

**Recommendation:** Use `--task-groups` when possible, or ensure your custom task datasets are already cached in `$HF_HOME` before scheduling.

## Collecting Results

After evaluations complete, collect results into a CSV.  `collect` **recursively** searches the given directory for every `jobs.csv` file and every `.json` result file, so you can point it at a top-level output folder that contains many sub-runs. Alongside the CSV/Markdown tables it writes `eval_results.json` — a versioned envelope that embeds the provenance (engine versions, model revisions, quantization, submitter) of the runs its rows came from, and gives each row its run, `--limit`, quantization and evaluation time; it is also the ingestion format for the ELLIOT evaluation dashboard. When the same result exists from a full evaluation and from a `--limit` test run, the full one is kept; limited and quantized rows are marked:

```
output/
├── hellaswag_mt1/
│   ├── jobs.csv
│   └── results/
├── hellaswag_mt2/
│   ├── jobs.csv
│   └── results/
└── global_mmlu1/
    ├── jobs.csv
    └── results/
```

```bash
# Basic collection — writes eval_results.csv, eval_results.json, eval_results.md
elliot-eval collect /path/to/eval-output-dir

# Check for missing evaluations and create a CSV for re-running them
elliot-eval collect /path/to/eval-output-dir --check --output-csv results.csv
```

Three output files are written next to your `--output-csv` path: the CSV (raw metric per row), a versioned JSON envelope, and a Markdown table with metrics normalized to a 0–100 scale.

Each row also records the sampling settings the engine used for that task (`generation`: temperature, top_p, maximum new tokens and so on). It is empty for tasks that don't generate text, such as multiple choice, and null when the engine recorded none. Rows also record the settings passed to the model's chat template (`chat_template_args`, for example `enable_thinking`) when the engine applied one. Runs of the same task with different settings are kept as separate rows: the Markdown table then gets a sampling settings column, and `elliot-eval compare` compares only rows whose settings match (a row without recorded settings matches any). `compare` marks scores from a quantized model or a `--limit` run.

All `jobs.csv` files found under `results_dir` are merged into one; if the same `(model_path, task_path, n_shot)` row appears in multiple files, one scheduled without `--limit` wins (it only counts as done once a full result exists), otherwise the later-sorted entry. Runs with different settings (`--load-in-4bit`/`--load-in-8bit`, `--chat-template-args`, `--gen-kwargs`, or `enable_thinking` in `LMMS_MODEL_ARGS`) are checked separately, so a finished run doesn't hide a failed one with other settings. The merged jobs list is then compared against all `.json` result files found recursively.

The `--check` flag outputs a `results_missing.csv` that can be used to re-schedule failed jobs:

```bash
elliot-eval schedule --eval-csv-path results_missing.csv
```

The CSV doesn't hold the settings of the run. `collect` prints the command with them; add your `--venv-path`. A score of NaN counts as missing too.

## CSV-Based Scheduling

For full control, provide a CSV file with columns: `model_path`, `task_path`, `n_shot`, and optionally `eval_suite` (one of `lm_eval` — the default, `lighteval`, `lmms_eval`, `evalchemy`, `judgearena`, or a contrib suite name). For `lmms_eval` rows you can name the lmms-eval class after a colon, such as `lmms_eval:qwen3_vl`; without one it is detected from the model:

```bash
elliot-eval schedule --eval-csv-path custom_evals.csv
```

> **Note:** field values must not contain commas, quotes, or newlines — the SLURM-side reader splits rows on commas, and scheduling rejects such rows with an error. Model args like `model,revision=...` are not supported.

## Installation

**Upgrading from `oellm-eval`?** Let queued jobs finish first. Their scripts still use files from the old installation. Both packages provide the `oellm-eval` command, so uninstall the old package **before** installing ELLIOT Eval.

- For a uv tool, run `uv tool uninstall oellm-eval`.
- In a virtual environment, run `uv pip uninstall oellm-eval` and use `uv pip install` with the Git URL below in that same environment.

For a standalone installation, run

```bash
uv tool install -p 3.12 git+https://github.com/elliot-project/elliot-cli.git
```

Update to latest:
```bash
uv tool upgrade elliot-eval
```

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

Later, we will add recommendation for a project-wide setting to share tools and models.

## Supported Clusters

Leonardo, LUMI, JURECA, Jupiter, Snellius, UFAL, and MareNostrum 5 — detected automatically from the login node's hostname (see [`elliot_eval/resources/clusters.yaml`](elliot_eval/resources/clusters.yaml)). Any value there can be overridden by exporting the environment variable before scheduling.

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
git clone https://github.com/elliot-project/elliot-cli.git elliot-eval
cd elliot-eval
uv sync --extra dev

# Run all unit tests
uv run pytest tests/ -v

# Download-only mode for testing
uv run elliot-eval schedule --models "EleutherAI/pythia-160m" --task-groups "open-sci-0.01" --download-only
```

## Documentation

### Cluster Setup

| Cluster | Guide |
|---|---|
| Leonardo (CINECA) | [docs/LEONARDO.md](docs/LEONARDO.md) |
| LUMI, JURECA | Coming soon |
| Snellius | Coming soon |

### Environment & Infrastructure

| Doc | Description |
|---|---|
| [Using a Virtual Environment](docs/VENV.md) | Setting up a custom venv with lm-eval, lmms-eval, and lighteval |
| [Container Workflow](docs/CONTAINERS.md) | How Apptainer containers are built, deployed, and used |

### Extending the Platform

| Doc | Description |
|---|---|
| [Adding Tasks & Task Groups](docs/TASKS.md) | YAML structure for defining new evaluation suites |
| [Contributing Custom Benchmarks](elliot_eval/contrib/CONTRIBUTING.md) | Step-by-step guide for adding a contrib plugin |
| [Contrib Registry](elliot_eval/contrib/README.md) | List of community-contributed benchmarks |

## Contributing Custom Benchmarks

There are three paths for adding benchmarks:

1. **Benchmark already in lm-eval / lighteval / lmms-eval** -- add a YAML entry to [`task-groups.yaml`](elliot_eval/resources/task-groups.yaml)
2. **Custom lm-eval task, no plugin** -- a task YAML plus optional prompt helpers in [`custom_lm_eval_tasks/`](elliot_eval/resources/custom_lm_eval_tasks/); TabFact and TimeSeriesExam are the reference implementations
3. **Fully custom benchmark** -- drop a contrib plugin into [`elliot_eval/contrib/`](elliot_eval/contrib/)

See the [Contributing Guide](elliot_eval/contrib/CONTRIBUTING.md) for step-by-step instructions.

## Deploying Containers

Containers are deployed manually since [PR #46](https://github.com/elliot-project/elliot-cli/pull/46). To build and deploy, select "Run workflow" in [Actions](https://github.com/elliot-project/elliot-cli/actions/workflows/build-and-push-apptainer.yml).

## Acknowledgements

ELLIOT Eval grew out of [oellm-eval](https://github.com/OpenEuroLLM/oellm-eval), the evaluation tool of the OpenEuroLLM project, and still merges its updates. It is developed in the European project [ELLIOT](https://www.elliot-ai.eu).
