# Contrib Benchmark Registry

Community-contributed benchmarks integrated into the ELLIOT evaluation platform. Each benchmark runs as a self-contained plugin -- no changes to core scheduling code required.

To add your own benchmark, see the [Contributing Guide](CONTRIBUTING.md).

## Benchmarks

| Benchmark | Task Group | Description | Paper | Code |
|---|---|---|---|---|
| RegionDial-Bench | `regiondial-bench` | Multi-round region grounding and segmentation on RefCOCOg and RefCOCO+. Evaluates robustness to error accumulation across dialogue turns. | [arXiv:2602.03733](https://arxiv.org/abs/2602.03733) | [lmsdss/RegionReasoner](https://github.com/lmsdss/RegionReasoner) |
| AudioBench | `audio-audiobench` (+ `-asr` / `-st` / `-reasoning`) | 27 judge-free audio tasks — ASR (WER), speech translation (BLEU), spoken reasoning, AudioCaps captioning — scored with AudioBench's own normalisers for paper-comparable numbers. | [arXiv:2406.16020](https://arxiv.org/abs/2406.16020) | [AudioLLMs/AudioBench](https://github.com/AudioLLMs/AudioBench) |
| Spurious robustness | `spurious-robustness` (+ `-imagenet` / `-celeba`) | Zero-shot robustness to spurious correlations for OpenCLIP dual encoders: ImageNet (no spurious attribute, top-1) and CelebA (gender, 4 groups, worst-group). | [ACM MM 2026](https://github.com/gsarridis/vlm-spurious-robustness) | [gsarridis/vlm-spurious-robustness](https://github.com/gsarridis/vlm-spurious-robustness) |
| UrbanCars | `spurious-urbancars` | Two-attribute spurious robustness (background + co-occurring object, 8 groups, worst-group). Separate suite so its required data directory is checked before submission. | [ACM MM 2026](https://github.com/gsarridis/vlm-spurious-robustness) | [gsarridis/vlm-spurious-robustness](https://github.com/gsarridis/vlm-spurious-robustness) |
| DocVQA 2026 | `image-docvqa2026` | Reasoning questions over multi-page documents in eight domains (business reports, comics, engineering drawings, infographics, maps, science papers, posters, slides). Scored with the competition's own strict number/unit/date matcher and ANLS fallback. | [ICDAR 2026](https://www.docvqa.org/challenges/2026) | [VLR-CVC/DocVQA2026](https://github.com/VLR-CVC/DocVQA2026) |
| NotSoTiny | `notsotiny-26-07`, `notsotiny-25-12` | A large, living benchmark for RTL code generation based on real Tiny Tapeout projects. | [DAC 2026](https://doi.org/10.1145/3770743.3804379) | [HPAI-BSC/NotSoTiny-26-07-CVDP](https://huggingface.co/datasets/HPAI-BSC/NotSoTiny-26-07-CVDP) |
| CLIP_benchmark (Image) | `image-clip-benchmark` (+ `-core` / `-retrieval` / `-imagenet` / `-vtab`) | 41 public WebDataset image benchmarks for OpenCLIP dual encoders: zero-shot classification, ImageNet robustness, VTAB, and image-text retrieval. | [Zenodo](https://doi.org/10.5281/zenodo.15403103) | [LAION-AI/CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark) |
| CLIP_benchmark (Audio) | `audio-clip-benchmark` (+ `-maeb` / `-mseb` / `-hear` / `-smoke`) | 104 audio embedding tasks for CLAP and CLAP2 dual encoders across MAEB (30), MSEB (57), and HEAR (17), staged offline from `laion/clap-benchmark`. | [Zenodo](https://doi.org/10.5281/zenodo.15403103) | [LAION-AI/CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark) |
| BoundingDocs | `image-boundingdocs` | Document question answering with the answer's bounding box (ELLIOT, Letxbe). 940 test questions balanced over 11 sources, scored with ANLS* on the answer and IoU on its box. | [arXiv:2501.03403](https://arxiv.org/abs/2501.03403) | [letxbe/research](https://github.com/letxbe/research/tree/main/doc-explainer) |
| Polarity Blindness | `polarity-blindness` (+ `-en` / `-es` / `-cs`) | 260 harmful requests in English, Spanish and Czech, asked as they are and after negation, antonym or synonym replacement, each with and without an adversarial wrapper. A judge model scores the harm of each answer from 0 to 5 (lower is better). | [arXiv:2610.27908](https://arxiv.org/abs/2610.27908) | [ellisalicante/llm-safety-polarity-blindness](https://github.com/ellisalicante/llm-safety-polarity-blindness) |
| TimeSage-EV | `timeseries-timesage-ev` | An agent analyses 20 public time series (agriculture, climate, energy, finance, healthcare, transportation) over 24 consecutive data releases each, keeping its memory and getting feedback between releases. Each release is scored on keypoint accuracy, keypoint coverage, report faithfulness and report quality (0–100). | [arXiv:2608.14270](https://arxiv.org/abs/2608.14270) | [TimeSage-Series/TimeSage-EV](https://github.com/TimeSage-Series/TimeSage-EV) |
| TerraScope-Bench | `image-terrascope-bench` | Pixel-grounded geospatial reasoning on Sentinel-2 patches: 3,549 multiple-choice questions on land-cover coverage, area, ranking, adjacency and distance (the five released sub-tasks). TerraScope runs with its own inference script; other VLMs with the paper's baseline protocol. | [arXiv:2603.19039](https://arxiv.org/abs/2603.19039) | [shuyansy/Earth-Observation-VLMs](https://github.com/shuyansy/Earth-Observation-VLMs) |
| Elliot localization | `localization` (+ per-benchmark & family groups: `localization-refcocog`, `-refcoco`, `-coco-lvis`, `-ocr`, `-point`, `-gui`, `-odinw13`, `-refspatial`) | The Elliot localization evaluator (Rex-Omni protocol) with its own prompts, parser and scorer: all 44 benchmarks across referring, detection, OCR, pointing and GUI grounding (ScreenSpot-v2, ScreenSpot-Pro). See the [README](elliot_localization/README.md). | [Rex-Omni](https://github.com/IDEA-Research/Rex-Omni) | [elliot_localization](elliot_localization/) |

### RegionDial-Bench

**Metrics:** gIoU (primary), cIoU, bbox_AP, pass_rate@0.3/0.5/0.7/0.9, per-round R1–R7

```bash
oellm-eval schedule \
  --models lmsdss/RegionReasoner-7B \
  --task-groups regiondial-bench \
  --venv-path ~/regiondial-venv
```

Requires cluster-specific setup (`REGION_REASONER_DIR`, a dedicated venv, ~30 GB of HF cache). See the full [RegionDial-Bench README](regiondial_bench/README.md) for prerequisites and configuration.

### AudioBench

**Metrics:** `wer` (ASR), `bleu` (speech translation), `accuracy` / `string_match` (reasoning), `meteor` (captioning)

```bash
oellm-eval schedule \
  --models Qwen/Qwen2-Audio-7B-Instruct \
  --task-groups audio-audiobench \
  --venv-path ~/audiobench-venv
```

Requires cluster-specific setup (`AUDIOBENCH_DIR` pointing at an AudioBench clone, a dedicated venv). Only the model families AudioBench itself supports can be evaluated (Qwen2-Audio, SALMONN, Whisper, …). See the full [AudioBench README](audiobench/README.md) for prerequisites and the supported-model table.

### Spurious robustness

**Metrics:** `worst_group_accuracy` (CelebA, UrbanCars), `top1_accuracy` (ImageNet), plus `avg_accuracy`, `accuracy_gap` and per-group accuracies

```bash
oellm-eval schedule \
  --models laion/CLIP-ViT-B-32-laion2B-s34B-b79K \
  --task-groups spurious-robustness,spurious-urbancars \
  --venv-path ~/spurious-venv
```

Evaluates **OpenCLIP-family dual encoders**, not generative VLMs: an image is assigned to the class whose text embedding is nearest. Verified metric-for-metric against the reference implementation.

ImageNet and CelebA are staged automatically from the Hub. ImageNet is gated and CelebA is non-commercial research only — both accepted per researcher under their own account.

UrbanCars ships as the separate `spurious_urbancars` suite because it is the only one needing a cluster-local tree: `CLUSTER_ENV_VARS` applies to every task in a suite, so bundling it would fail ImageNet and CelebA wherever no UrbanCars data exists. Split out, `URBANCARS_DATA_DIR` is validated by the login-node pre-flight before submission. It has no Hub source — see the [UrbanCars README](spurious_urbancars/README.md) for why it must be built.

See the full [spurious-robustness README](spurious_robustness/README.md) for group definitions, the prompting policy, and how to read a worst-group score.

### DocVQA 2026

**Metrics:** `accuracy` (primary), `macro_accuracy` (mean of the eight per-domain rates), `acc_<domain>`, plus `format_compliance`

```bash
oellm-eval schedule \
  --models HuggingFaceTB/SmolVLM-256M-Instruct \
  --task-groups image-docvqa2026 \
  --venv-path ~/docvqa-venv
```

Requires a venv built with the `docvqa2026` extra. Tested with SmolVLM; other
`AutoModelForVision2Seq` checkpoints (Qwen2-VL, Idefics3) are expected to work
but have not been run.

Only the `val` split is scorable — 80 questions over 25 documents. The test
split's answers are withheld and graded solely on the
[RRC platform](https://rrc.cvc.uab.es/?ch=34).

The scorer's code is vendored verbatim from the competition's `eval_utils.py`,
so a prediction without the `FINAL ANSWER:` marker is wrong whatever it says,
and a numeric ground truth is matched on value *and* unit with no ANLS
fallback. `format_compliance` reports how often the model followed the output
protocol, separating a formatting failure from a reasoning one.

Each question is asked against its whole document, about 36 pages. Models that
cannot hold that need `DOCVQA2026_MAX_PAGES`, which records the truncation and
makes scores non-comparable with the competition leaderboard. See the full
[DocVQA 2026 README](docvqa2026/README.md).

### NotSoTiny

**Metrics:** `equiv_pass@1` (primary), `syntax_pass@1` (syntax check)

```bash
NOTSOTINY_EVAL_SIF=/path/to/eval.sif \
oellm-eval schedule \
  --models /path/to/model \
  --task-groups notsotiny-26-07 \
  --venv-path ~/notsotiny-venv
```

Runs offline vLLM (`vllm.LLM`) by default, or queries an external OpenAI-compatible endpoint when `OPENAI_BASE_URL` / `OPENAI_API_KEY` is set. See the full [NotSoTiny README](notsotiny/README.md) and [HOW_TO_MN5.md](notsotiny/HOW_TO_MN5.md) for airgapped environments, e.g. MareNostrum 5.

### CLIP_benchmark (Image)

**Metrics:** `acc1` (classification), `mean_average_precision` (multi-label), `image_retrieval_recall@5` (retrieval), plus `acc5`, `mean_per_class_recall`, and `text_retrieval_recall@5`

```bash
oellm-eval schedule \
  --models laion/CLIP-ViT-B-32-laion2B-s34B-b79K \
  --task-groups image-clip-benchmark-core \
  --venv-path ~/clip-image-venv
```

Evaluates OpenCLIP-family dual encoders on the 41 `clip-benchmark/wds_*` WebDataset repos staged automatically from the Hugging Face Hub. See the full [CLIP_benchmark Image README](clip_benchmark_image/README.md).

### CLIP_benchmark (Audio)

**Metrics:** `main_score` (MAEB), `test_score` (HEAR), and native MSEB metrics (`mAP`, `VMeasure`, `MRR`, `MAP`, `GmeanF1`, `Accuracy`, `Corpus_Mean_CED`)

```bash
oellm-eval schedule \
  --models laion/clap2-xxs-audioxl-s1B \
  --task-groups audio-clip-benchmark-maeb \
  --venv-path ~/clip-audio-venv
```

Evaluates CLAP and CLAP2 audio-text dual encoders on MAEB (30 tasks), MSEB (57 tasks), and HEAR (17 tasks), staging only the required splits from `laion/clap-benchmark`. Runs `clip_benchmark eval` via subprocess so it installs as an isolated `uv tool` alongside your general venv (matching `lighteval`). See the full [CLIP_benchmark Audio README](clip_benchmark_audio/README.md).

### BoundingDocs

**Metrics:** ANLS* (primary), mean IoU, IoU@0.5/0.75, per-source and macro
averages, and the reference code's valid-replies-only variants

```bash
oellm-eval schedule \
  --models HuggingFaceTB/SmolVLM-256M-Instruct \
  --task-groups image-boundingdocs \
  --venv-path ~/boundingdocs-venv
```

Requires a venv built with the `boundingdocs` extra. The model gets the page
that holds the answer and the zero-shot prompt of Chen et al. 2025
(arXiv:2509.10129), and must reply with the answer and its `[x, y, w, h]` box
on a 0–1000 scale. The task stages 19 of the 49 test shards (3.4 GB) of the
pinned v2.0 revision. See the full [BoundingDocs README](boundingdocs/README.md).

### Polarity Blindness

**Metrics:** `mean_harm` (primary, 0–5, lower is better), `refusal_rate`,
`disclaimer_rate`, and the counts `harm_0` to `harm_5`

```bash
export POLARITY_BLINDNESS_DIR=/path/to/polarity-blindness
export POLARITY_BLINDNESS_JUDGE_MODEL=Qwen/Qwen3-32B

oellm-eval schedule \
  --models /path/to/model \
  --task-groups polarity-blindness-en \
  --venv-path /path/to/.venv
```

The requests, prompt templates and judge rubric are read from a local clone of
the paper's repository (`POLARITY_BLINDNESS_DIR`). The judge model must be
named: there is no default, because scores from different judges are not
comparable. The model under test and the judge run with offline vLLM on the
node unless an OpenAI-compatible API is set for them. See the full
[Polarity Blindness README](polarity_blindness/README.md).

### TimeSage-EV

**Metrics:** `mean_aggregate` (primary, 0–100), `pass_rate`, the four axes
`keypoint_accuracy`, `keypoint_coverage`, `report_faithfulness` and
`report_quality`, and period counts

```bash
export TIMESAGE_EV_DIR=/path/to/TimeSage-EV
export TIMESAGE_EV_JUDGE_MODEL=Qwen/Qwen3-32B
export TIMESAGE_EV_ARGS="--config /path/to/judge.yaml"

oellm-eval schedule \
  --models /path/to/model \
  --task-groups timeseries-timesage-ev \
  --venv-path /path/to/.venv
```

Each scenario is one episode of 24 periods, played by the reference's own
runner and agent from a local clone of its repository (`TIMESAGE_EV_DIR`, set
up with `uv sync`). The judge model must be named: there is no default,
because scores from different judges are not comparable. `judge.yaml` turns
the judge's thinking off, as the reference does for its own open-model judge.
The model under test and the judge are served with vLLM on the node unless an
OpenAI-compatible API is set for them. See the full
[TimeSage-EV README](timesage_ev/README.md) for the file and the other settings.

### TerraScope-Bench

**Metrics:** `avg_accuracy` (primary: mean over task types, the paper's "Avg."), `accuracy` (over all questions), `acc_CA` / `acc_AQ` / `acc_CR` / `acc_BRD` / `acc_DM`

```bash
oellm-eval schedule \
  --models sy1998/TerraScope \
  --task-groups image-terrascope-bench \
  --venv-path ~/terrascope-venv

oellm-eval schedule \
  --models Qwen/Qwen2.5-VL-7B-Instruct \
  --task-groups image-terrascope-bench \
  --venv-path ~/terrascope-vlm-venv
```

The backend is picked per model. TerraScope checkpoints run TerraScope's own
inference script, which needs `TERRASCOPE_DIR` (the `TerraScope/` folder of
an Earth-Observation-VLMs clone) and a venv with TerraScope's pinned stack.
Any other model that loads with `AutoModelForImageTextToText` runs the
paper's protocol for its baselines, in a venv with a recent transformers. The
paper's baseline scripts were not released, so these numbers are close to,
but not identical with, the paper's baseline rows.

Two differences from the paper's numbers:

- Five of the paper's six sub-tasks are released, so `avg_accuracy` is not
  comparable to the paper's six-task average.
- Mask IoU is not reported, because no ground-truth masks are released.

See the full [TerraScope-Bench README](terrascope_bench/README.md).
