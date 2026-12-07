# CLIP_benchmark (Image)

Zero-shot image classification, ImageNet distribution-shift robustness, VTAB, and
image-text retrieval for CLIP-style dual encoders via
[LAION-AI/CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark) (MIT).

## Why a contrib suite

CLIP_benchmark evaluates dual-encoder image/text embedding similarity rather than
autoregressive generation, so it cannot run through lm-eval or lmms-eval. Scores
are directly comparable with standalone `clip_benchmark eval`.

## Task groups

| Group | Tasks | Primary metric |
|---|---|---|
| `clip-benchmark-image` | All 41 `clip-benchmark/wds_*` tasks | `acc1` / `mean_average_precision` / `image_retrieval_recall@5` |
| `clip-benchmark-image-core` | 7 fast representative tasks (CIFAR-10/100, Pets, Flowers, DTD, Flickr8k, ImageNetV2) | Same per task |
| `clip-benchmark-image-retrieval` | MSCOCO Captions, Flickr8k, Flickr30k | `image_retrieval_recall@5` |
| `clip-benchmark-image-imagenet` | ImageNet-1k, V2, Sketch, A, R, O, ObjectNet | `acc1` |
| `clip-benchmark-image-vtab` | 20 VTAB classification tasks | `acc1` |

## Data and offline execution

All 41 datasets are hosted as WebDataset tars under `clip-benchmark/wds_*` on the
Hugging Face Hub. Each task declares `hf_dataset_files` for its `test/*` shards
and metadata files, so `oellm-eval schedule` pre-stages only the requested tasks
on the login node into `$HF_HOME/hub`. Compute nodes run fully offline with
`HF_HUB_OFFLINE=1` and zero external downloads.

## Install

```bash
uv pip install '.[clip-benchmark-image]'
```

## Usage

```bash
# Local smoke test
oellm-eval schedule \
  --local \
  --venv-path /path/to/clip-image-venv \
  --models laion/CLIP-ViT-B-32-laion2B-s34B-b79K \
  --tasks clip_benchmark_image_vtab_cifar10 \
  --n-shot 0 \
  --limit 64

# Full cluster run
oellm-eval schedule \
  --venv-path /path/to/clip-image-venv \
  --models laion/CLIP-ViT-B-32-laion2B-s34B-b79K \
  --task-groups clip-benchmark-image-core
```

Model paths may be Hugging Face repo IDs (auto-prefixed with `hf-hub:`), local
directories (auto-prefixed with `local-dir:`), explicit `hf-hub:` / `local-dir:`
specs, or comma-separated `<arch>,<pretrained>` OpenCLIP pairs.

## Optional environment variables

- `CLIP_BENCHMARK_BATCH_SIZE`: batch size (default `64`).
- `CLIP_BENCHMARK_NUM_WORKERS`: DataLoader worker count (default `4`).
- `CLIP_BENCHMARK_MODEL_TYPE`: CLIP_benchmark model backend (default `open_clip`).
- `CLIP_BENCHMARK_NO_AMP`: set to `1` to disable mixed precision.
