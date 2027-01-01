# Container Workflow

## Overview

Maintainers start the Apptainer build manually in GitHub Actions. The workflow publishes images to [`openeurollm/evaluation_singularity_images`](https://huggingface.co/datasets/openeurollm/evaluation_singularity_images).

## How It Works

1. Definition files live in `containers/<cluster>.def`
2. Builds are triggered **manually** ("Run workflow" on the [build-and-push-apptainer](../.github/workflows/build-and-push-apptainer.yml) action — manual since PR #46). The workflow provisions [Lambda Labs](https://lambda.com/) GPU instances via [SkyPilot](https://docs.skypilot.ai/en/latest/) and builds all containers in parallel
3. Built `.sif` images are uploaded to HuggingFace Hub
4. Clusters pull the image specified in `elliot_eval/resources/clusters.yaml` via `EVAL_CONTAINER_IMAGE`

Images are compressed with zstd (level 3) via mksquashfs for a good balance of size and build speed.

## Engines in the images

The cluster images include `lm-eval` and an isolated `lighteval` tool. The
Leonardo, LUMI and CI images also include JudgeArena.

## Image, video and audio evaluation

Use `--venv-path` for `lmms-eval`, evalchemy and plugin suites. The environment
check rejects these suites in container mode, even with a custom image.
Follow the [general environment setup](VENV.md#setup-general-venv) to install
`lmms-eval` alongside the CLI extras. [Newer Qwen models](VENV.md#newer-qwen-models)
need their own environment.

## Adding a New Cluster

1. Create `containers/<cluster>.def` with the appropriate base image:
   - NVIDIA: `nvcr.io/nvidia/pytorch:25.06-py3` (or newer)
   - AMD/ROCm: `rocm/pytorch:rocm6.4.1_ubuntu24.04_py3.12_pytorch_release_2.7.1` (or newer)

2. Add the cluster to the matrix in `.github/workflows/build-and-push-apptainer.yml`:
   ```yaml
   matrix:
     include:
       - image: <new-cluster>
         arch: arm64  # omit for default x86_64
   ```

3. Add cluster configuration to `elliot_eval/resources/clusters.yaml`:
   ```yaml
   <cluster>:
     hostname_pattern: "<pattern>"
     EVAL_BASE_DIR: "<path>"
     PARTITION: "<partition>"
     ACCOUNT: "<account>"
     QUEUE_LIMIT: <limit>
     EVAL_CONTAINER_IMAGE: "eval_env-<cluster>.sif"
     SINGULARITY_ARGS: "--nv"  # or "--rocm" for AMD
   ```

4. Once the changes land on `main`, open the [Apptainer workflow](https://github.com/elliot-project/elliot-eval/actions/workflows/build-and-push-apptainer.yml) and select **Run workflow**.

## JudgeArena on LUMI

`containers/lumi.def` includes lm-eval, lighteval, JudgeArena, and VLLM.
Use the combined image with `SINGULARITY_ARGS=""`:

```bash
export SINGULARITY_ARGS=""

elliot-eval schedule \
  --models /path/to/model \
  --task-groups judgearena \
  --download-only

elliot-eval schedule \
  --models /path/to/model \
  --tasks arena-hard-v0.1 \
  --n-shot 0 \
  --limit 1 \
  --judgearena-kwargs '{"judge.model":"VLLM/<judge>"}'
```
