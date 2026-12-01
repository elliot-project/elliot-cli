# Running NotSoTiny on MareNostrum 5

MareNostrum 5 login and compute nodes have no internet access, so the dataset
cache, Singularity eval image, and Python 3.12 environment must be prepared on a
machine with internet before running.

## 1. Pre-requisites (machine with internet)

Prepare a directory to copy to MN5 (for example `$HOME/elliot-mn5`):

```
elliot-mn5/
├── venv/       # x86_64 Python 3.12 environment with oellm-eval[notsotiny]
├── hf_home/    # Hugging Face cache containing the NotSoTiny JSONL(s)
└── eval.sif    # Singularity eval image (Icarus Verilog & Yosys)
```

Download the dataset release(s) and pull the evaluation image:

```bash
export HF_HOME="$PWD/elliot-mn5/hf_home"
hf download --repo-type dataset HPAI-BSC/NotSoTiny-26-07-CVDP NotSoTiny-26-07-cvdp.jsonl
hf download --repo-type dataset HPAI-BSC/NotSoTiny-25-12-CVDP NotSoTiny-25-12-cvdp.jsonl

singularity pull elliot-mn5/eval.sif docker://ggcr0/turtle-eval:2.3.4
```

Copy `elliot-mn5/` to MN5.

## 2. Run

> [!IMPORTANT]
> Requires an OpenAI-compatible endpoint reachable at `OPENAI_BASE_URL` (e.g. `vllm serve`).

```bash
module load singularity

export OPENAI_BASE_URL="http://<host>:<port>/v1"
export NOTSOTINY_EVAL_SIF="$HOME/elliot-mn5/eval.sif"
export HF_HOME="$HOME/elliot-mn5/hf_home"
export EVAL_OUTPUT_DIR="$HOME/elliot-mn5/oellm-output"
export NOTSOTINY_GENERATIONS_DIR="$EVAL_OUTPUT_DIR/notsotiny"
export NOTSOTINY_SHUTTLES=ttgf26b  # optional; unset to run the full release

"$HOME/elliot-mn5/venv/bin/oellm-eval" schedule \
    --models <served-model-name> \
    --task-groups notsotiny-26-07 \
    --venv-path "$HOME/elliot-mn5/venv" \
    --local \
    --skip-checks
```

## 3. Collect results

```bash
"$HOME/elliot-mn5/venv/bin/oellm-eval" collect "$HOME/elliot-mn5/oellm-output"
```
