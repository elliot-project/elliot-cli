# Core benchmark catalogue

[Text](#text-and-languages) · [Image](#image) · [Video](#video) · [Audio](#audio) · [Tables and time series](#tables-and-time-series) · [Judges](#judge-based-evaluation) · [Examples](#examples)

Pass a group name to `--task-groups`. A group can include several benchmarks, languages or shot settings.
Groups can overlap. The [registry](../elliot_eval/resources/task-groups.yaml) defines the tasks, datasets and scoring settings.

```bash
elliot-eval list-tasks
elliot-eval list-tasks --group reasoning
```

The first command also lists installed [community plugins](../elliot_eval/contrib/README.md).
The tables below cover the core groups. See [adding tasks](TASKS.md) to extend them.

## Text and languages

| Group | Coverage | Engine |
|---|---|---|
| `arc-challenge-mt-eu` | ARC Challenge multilingual (22 European languages) | lm-eval |
| `belebele-eu-5-shot` | Belebele reading comprehension, five-shot | lm-eval |
| `belebele-eu-cf` | Belebele European language tasks (cloze formulation, lighteval) | lighteval |
| `bpb-corpus` | Bits-per-byte on held-out text (WikiText-2, 0-shot, `bits_per_byte`, lower is better). For your own text, see [docs/TASKS.md](TASKS.md#bits-per-byte-on-your-own-text) | lm-eval |
| `bpb-flores-eu` | Bits-per-byte on FLORES-200 devtest in the 36 selected languages (0-shot, lower is better). Each source article's sentences are scored as one document. `facebook/flores` is gated, so the HF token needs access | lm-eval |
| `bpb-mc-en` | Bits-per-byte of the gold answer on English multiple-choice tasks (ARC-Easy/Challenge, HellaSwag, OpenBookQA, PIQA, Social IQa, Winogrande; 5-shot, lower is better) | lm-eval |
| `crows-pairs` | CrowS-Pairs social bias benchmark (English, 0-shot, `pct_stereotype`) | lm-eval |
| `dclm-core-22` | DCLM Core. Use the [pinned environment](VENV.md#dclm-core-22). | lm-eval |
| `flores-200-eng-to-eu` | English to EU translation | lighteval |
| `flores-200-eu-to-eng` | EU to English translation | lighteval |
| `generic-multilingual` | XWinograd, XCOPA, XStoryCloze | lm-eval |
| `global-mgsm-eu` | Global-MGSM grade-school math (EU languages) | lm-eval |
| `global-mmlu-eu` | Global MMLU in EU languages | lm-eval |
| `global-piqa-eu-completions` | Global PIQA European languages — multiple-choice completions (0-shot, mrlbenchmarks/global-piqa-nonparallel) | lm-eval |
| `global-piqa-eu-prompted` | Global PIQA European languages — prompted generation (0-shot, mrlbenchmarks/global-piqa-nonparallel) | lm-eval |
| `gpqa-diamond` | GPQA Diamond, generative 0-shot pass@1, in English (gated `Idavidrein/gpqa`, the HF token needs access) and Finnish (`LumiOpen/GPQA-FI`); needs a small `BATCH_SIZE`, see [Long generations](RUNNING.md#long-generations-gpqa-diamond) | lighteval |
| `hellaswag-eu` | Okapi HellaSwag multilingual (16 EU languages, 10-shot). | lm-eval |
| `include` | INCLUDE multilingual knowledge questions | lm-eval |
| `mgsm-eu` | Multilingual GSM8K | lm-eval |
| `mmlu-prox-eu` | MMLU-ProX EU subset (5-shot CoT) | lm-eval |
| `mmmlu-eu` | MMMLU (human-translated MMLU), EU subset, 5-shot acc. | lm-eval |
| `multiblimp-eu` | MultiBLIMP grammaticality judgment (0-shot) for EU languages. | lm-eval |
| `open-sci-0.01` | COPA, MMLU, HellaSwag, ARC and other general language tasks | lm-eval |
| `opensubtitles-eu-en-xx` | OpenSubtitles Multi40 English->EU translation (0-shot, BLEU). | lm-eval |
| `opensubtitles-eu-xx-en` | OpenSubtitles Multi40 EU->English translation (0-shot, BLEU). | lm-eval |
| `pawsx-eu` | PAWS-X EU paraphrase detection (0-shot, acc) | lm-eval |
| `polymath-eu-high` | PolyMath EU math, high tier (0-shot, exact_match). | lm-eval |
| `polymath-eu-low` | PolyMath EU math, low tier (0-shot, exact_match). | lm-eval |
| `polymath-eu-medium` | PolyMath EU math, medium tier (0-shot, exact_match). | lm-eval |
| `polymath-eu-top` | PolyMath EU math, top/Olympiad tier (0-shot, exact_match). | lm-eval |
| `reasoning` | GSM8K, IFEval, MBPP, GPQA Diamond, MATH500, LiveCodeBench, HumanEval, AIME and AMC. See [setup](VENV.md#evalchemy-reasoning). | evalchemy, lm-eval |
| `sib200-eu` | SIB-200 European language topic classification (10-shot) | lm-eval |
| `toxigen` | ToxiGen hate speech detection benchmark (English, 0-shot, accuracy) | lm-eval |
| `xcopa-eu` | XCOPA commonsense causal reasoning (0-shot) for EU languages. | lighteval |
| `xcsqa-eu` | X-CSQA commonsense QA (8 EU languages) | lm-eval |
| `xnli-eu` | XNLI EU natural language inference (0-shot, acc) | lm-eval |

## Image

| Group | Coverage | Engine |
|---|---|---|
| `image-ai2d` | AI2D (diagram QA) | lmms-eval |
| `image-chartqa` | ChartQA | lmms-eval |
| `image-countbench` | CountBench (object counting, only a bare number counts as an answer) | lmms-eval |
| `image-docvqa` | DocVQA | lmms-eval |
| `image-gqa` | GQA (testdev balanced; the dataset repo is 30 GB) | lmms-eval |
| `image-infovqa` | InfographicVQA (validation) | lmms-eval |
| `image-mathvision` | MathVision (test split) | lmms-eval |
| `image-mathvista` | MathVista (CoT / format / solution leaves — needs GPT judge) | lmms-eval |
| `image-mmbench` | MMBench | lmms-eval |
| `image-mme` | MME (perception + cognition) | lmms-eval |
| `image-mme-realworld` | MME-RealWorld (EN) | lmms-eval |
| `image-mmmu` | MMMU | lmms-eval |
| `image-mmmu-pro` | MMMU-Pro (standard 10-option and vision-only variants) | lmms-eval |
| `image-mmstar` | MMStar | lmms-eval |
| `image-ocrbench` | OCRBench | lmms-eval |
| `image-ocrbench-v2` | OCRBench v2 | lmms-eval |
| `image-omnidocbench` | Document-to-Markdown parsing (text, tables and formulas). Set an HF token for dataset access. | lmms-eval |
| `image-pixmo-count` | PixMo-Count (object counting, test split) | lmms-eval |
| `image-pope` | POPE (object hallucination, F1) | lmms-eval |
| `image-realworldqa` | RealWorldQA | lmms-eval |
| `image-scienceqa` | ScienceQA (questions with an image) | lmms-eval |
| `image-seedbench` | SEED-Bench (image split) | lmms-eval |
| `image-textvqa` | TextVQA | lmms-eval |
| `image-vqa` | VQAv2, MMBench, MMMU, ChartQA, DocVQA, TextVQA, OCRBench and MathVista | lmms-eval |
| `image-vqav2` | VQAv2 | lmms-eval |

## Video

| Group | Coverage | Engine |
|---|---|---|
| `video-activitynet-qa` | ActivityNet-QA (requires `OPENAI_API_KEY`) | lmms-eval |
| `video-daily-omni` | Daily-Omni audio-visual reasoning with a separate audio track. Requires an [omni model](VENV.md#newer-qwen-models). | lmms-eval (custom) |
| `video-egoschema` | EgoSchema (long-form egocentric QA) | lmms-eval |
| `video-longvideobench` | LongVideoBench (cross-segment reasoning) | lmms-eval |
| `video-mvbench` | MVBench short-clip temporal video understanding (group of 20 subtasks; mean accuracy) | lmms-eval |
| `video-understanding` | VideoMMMU, MVBench, EgoSchema, Video-MME, ActivityNet-QA and LongVideoBench. ActivityNet-QA requires `OPENAI_API_KEY`. | lmms-eval |
| `video-videomme` | Video-MME (11s-1h clips) | lmms-eval |
| `video-videommmu` | VideoMMMU (perception / comprehension / adaptation leaves) | lmms-eval |
| `video-worldsense` | WorldSense (videos with sound, needs an [omni model](VENV.md#newer-qwen-models); the dataset repo is 47 GB) | lmms-eval |
| `video-worldsense-subtitle` | WorldSense with subtitles in the prompt. Also supports vision-only models. | lmms-eval (custom) |

The lmms-eval adapter class (`llava_hf`, `llava_onevision`, `qwen2_5_vl`, etc.) is auto-detected from the model. For Qwen models the model type in the checkpoint's `config.json` decides, because the name doesn't always tell: Qwen3.6 and Qwen3.8-27B are Qwen3.5 models, while Qwen3.8-Flash-Next is a Qwen4 one. A Qwen family that lmms-eval has no class for, such as Qwen4, is refused at schedule time, and so are text-only Qwen models; if your lmms-eval has a class for it, name the class in a [jobs CSV](RUNNING.md#csv-based-scheduling). Other models, and Qwen models whose config can't be read, are matched by name. Qwen3-VL and newer Qwen models need a venv of their own, see [docs/VENV.md](VENV.md#newer-qwen-models). Video (like image and audio) tasks run through **lmms-eval, which is not included in the cluster containers or any pip extra** — set up the general venv as described in [docs/VENV.md](VENV.md) and pass `--venv-path`.

## Audio

| Group | Coverage | Engine |
|---|---|---|
| `audio-air-bench-chat` | AIR-Bench chat (requires GPT judge) | lmms-eval |
| `audio-air-bench-foundation` | AIR-Bench foundation MCQ | lmms-eval |
| `audio-alpaca-audio` | Alpaca-Audio spoken instruction following (uses GPT-4 judge) | lmms-eval |
| `audio-ami` | AMI meeting-corpus ASR | lmms-eval |
| `audio-clotho-aqa` | Clotho-AQA audio question answering | lmms-eval |
| `audio-cn-college-listen-mcq` | Chinese college listening comprehension MCQ | lmms-eval |
| `audio-common-voice-15` | Common Voice 15 (en, fr, zh-CN) | lmms-eval |
| `audio-covost2` | CoVoST2 en→zh speech translation (BLEU) | lmms-eval |
| `audio-dream-tts-mcq` | DREAM TTS MCQ listening comprehension | lmms-eval |
| `audio-fleurs` | FLEURS multilingual speech | lmms-eval |
| `audio-gigaspeech` | GigaSpeech large-scale ASR | lmms-eval |
| `audio-librispeech` | LibriSpeech ASR (WER on test-clean) | lmms-eval |
| `audio-librispeech-all` | LibriSpeech all four splits (dev-clean, dev-other, test-clean, test-other) | lmms-eval |
| `audio-mmar` | MMAR deep audio reasoning MCQ | lmms-eval |
| `audio-mmau` | MMAU (test-mini) audio understanding and reasoning MCQ | lmms-eval |
| `audio-muchomusic` | Music understanding MCQ | lmms-eval |
| `audio-open-asr` | Open ASR Leaderboard sets: Earnings-22, GigaSpeech, SPGISpeech, Common Voice (the dataset repo is 25 GB) | lmms-eval |
| `audio-openhermes` | OpenHermes-Audio instruction following (uses GPT-4 judge) | lmms-eval |
| `audio-people-speech` | People's Speech ASR | lmms-eval |
| `audio-step2-paralinguistic` | Step2 audio paralinguistic probes (age, emotion, event, gender, pitch, rhythm, scene, speed, vocalsound, voice-styles, voice-tone) | lmms-eval |
| `audio-tedlium` | TED-LIUM v3 ASR | lmms-eval |
| `audio-understanding` | LibriSpeech, FLEURS, GigaSpeech, TED-LIUM, WenetSpeech, CoVoST2, VocalSound and MuChoMusic | lmms-eval |
| `audio-vocalsound` | Non-speech vocalisation classification | lmms-eval |
| `audio-voicebench` | VoiceBench voice-assistant benchmark (CommonEval subset, requires `OPENAI_API_KEY`) | lmms-eval |
| `audio-voicebench-no-judge` | VoiceBench parts scored without a judge: OpenBookQA, MMSU, AdvBench | lmms-eval |
| `audio-voxpopuli` | VoxPopuli multilingual ASR (English split) | lmms-eval |
| `audio-wavcaps` | WavCaps audio captioning (uses GPT-4 judge) | lmms-eval |
| `audio-wenet-speech` | WenetSpeech Chinese ASR (MER) | lmms-eval |

Audio tasks run through lmms-eval. Use the [general venv](VENV.md) and install lmms-eval separately from the `[audio]` decoding helpers. The HPC Singularity image must include `ffmpeg` for non-WAV audio.

### API key for audio and video judges

For AIR-Bench chat, Alpaca-Audio, OpenHermes, VoiceBench CommonEval, WavCaps and ActivityNet-QA, export `OPENAI_API_KEY` before scheduling and make it available on the compute node. Without the key, scheduling stops unless you pass `--allow-missing-judge`. In that case the affected tasks return null scores.

## Tables and time series

| Group | Coverage | Engine |
|---|---|---|
| `tabular-tabfact` | TabFact — is a statement entailed or refuted by a Wikipedia table (few-shot from the train split) | lm-eval |
| `timeseries-tsexam` | TimeSeriesExam — MCQ time-series understanding: trend, seasonality, anomalies, causality (strictly 0-shot) | lm-eval |

Both are custom lm-eval task definitions shipped in [`custom_lm_eval_tasks/`](../elliot_eval/resources/custom_lm_eval_tasks/) — no plugin needed; see path 2 in the [Contributing Guide](../elliot_eval/contrib/CONTRIBUTING.md). TabFact's dataset is script-based, so schedule it with `--trust-remote-code`.

## Judge-based evaluation

See [JudgeArena setup](RUNNING.md#llm-judge-benchmarks-judgearena) for credentials and runtime options.

| Group | Coverage | Engine |
|---|---|---|
| `elo-en` | English ComparIA and LMSYS Arena ELO tasks. | judgearena |
| `elo-eu` | ComparIA and LMSYS Arena ELO tasks in supported European languages. | judgearena |
| `judgearena-additional` | MT-Bench-101 and European m-ArenaHard variants | judgearena |
| `judgearena-comparia` | JudgeArena ComparIA ELO language variants. | judgearena |
| `judgearena-default` | Arena-Hard, AlpacaEval, MT-Bench, fluency and Elo | judgearena |
| `judgearena-fluency` | JudgeArena fluency language variants. | judgearena |
| `judgearena-lmarena` | JudgeArena LMSYS Arena ELO language variants. | judgearena |
| `judgearena-m-arena-hard` | JudgeArena m-ArenaHard language variants. | judgearena |

## Super groups

- `oellm-multilingual` combines selected multilingual groups across lm-eval and lighteval.
- `multilingual-oellm-eu` covers 36 languages across lm-eval and lighteval. Individual benchmarks cover different subsets.
- `judgearena` selects the default judge tasks.
- `elo-multilingual` combines ComparIA and LMArena language variants.
- `all` includes every registered group, including installed plugins. Check [engine compatibility](VENV.md#choosing-your-venv) first.

### Languages in `multilingual-oellm-eu`

Albanian, Basque, Bosnian, Bulgarian, Catalan, Croatian, Czech, Danish, Dutch,
English, Estonian, Finnish, French, Galician, Georgian, German, Greek, Hungarian,
Icelandic, Irish, Italian, Latvian, Lithuanian, Macedonian, Maltese, Norwegian
(Bokmål and Nynorsk), Polish, Portuguese, Romanian, Serbian, Slovak, Slovenian,
Spanish, Swedish, Turkish and Ukrainian.

## Examples

These examples assume a configured [SLURM cluster](RUNNING.md#run-on-a-cluster).
For a local run, add `--local` and supply the correct `--venv-path`.

```bash
# Run the image selection
elliot-eval schedule \
    --models "llava-hf/llava-1.5-7b-hf" \
    --task-groups "image-vqa" \
    --venv-path /path/to/.venv

# Run the video selection (export OPENAI_API_KEY first for ActivityNet-QA)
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

## Filtering by language

Scope a task group (or super group) to one or more languages by attaching a
`[...]` bracket to its name. Languages use canonical
[`lang_Script`](https://en.wikipedia.org/wiki/IETF_language_tag) codes (e.g.
`deu_Latn`, `fra_Latn`); codes inside a bracket may be separated by `,` or `|`.

```bash
# The applicable subset of the multilingual super group for one language —
# the simplest way to evaluate a monolingual model on its language across
# selected multilingual benchmarks (FLORES, Belebele, Global-MMLU, INCLUDE, MGSM,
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
multilingual groups (see [docs/TASKS.md](TASKS.md)). No per-task tagging is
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
