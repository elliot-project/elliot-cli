# CLIP_benchmark (Image)

Zero-shot image classification, ImageNet robustness, VTAB, and image-text
retrieval for OpenCLIP dual encoders via
[LAION-AI/CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark) (MIT).

## Task groups

| Group | Tasks | Primary metric |
|---|---|---|
| `clip-benchmark-image` | All 41 `clip-benchmark/wds_*` tasks | `acc1` / `mean_average_precision` / `image_retrieval_recall@5` |
| `clip-benchmark-image-core` | 7 fast tasks (CIFAR-10/100, Pets, Flowers, DTD, Flickr8k, ImageNetV2) | Same per task |
| `clip-benchmark-image-retrieval` | MSCOCO Captions, Flickr8k, Flickr30k | `image_retrieval_recall@5` |
| `clip-benchmark-image-imagenet` | ImageNet-1k, V2, Sketch, A, R, O, ObjectNet | `acc1` |
| `clip-benchmark-image-vtab` | 20 VTAB classification tasks | `acc1` |

Each task pre-stages only its `test/*` shards and metadata from
`clip-benchmark/wds_*` into `$HF_HOME/hub`, so compute nodes run fully offline.

## Install & Usage

```bash
uv pip install '.[clip-benchmark-image]'

# Local smoke test
oellm-eval schedule --local --venv-path /path/to/venv \
  --models laion/CLIP-ViT-B-32-laion2B-s34B-b79K \
  --tasks clip_benchmark_image_vtab_cifar10 --n-shot 0 --limit 64

# Cluster run
oellm-eval schedule --venv-path /path/to/venv \
  --models laion/CLIP-ViT-B-32-laion2B-s34B-b79K \
  --task-groups clip-benchmark-image-core
```

Optional env vars: `CLIP_BENCHMARK_BATCH_SIZE` (default `64`),
`CLIP_BENCHMARK_NUM_WORKERS` (default `4`).
