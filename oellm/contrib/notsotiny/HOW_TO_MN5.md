# NotSoTiny on MareNostrum 5

MN5 has no internet, not even on the login or transfer nodes. Prepare everything
on a Linux x86_64 machine with internet, then copy it in through the transfer
node (`transfer1.bsc.es`).

## 1. Prepare (machine with internet)

```bash
B=$PWD/elliot-mn5 && mkdir -p $B

# Self-contained Python 3.12 with elliot-cli (MN5's python3 is 3.9)
uv python install 3.12 --install-dir /tmp/pythons
mv /tmp/pythons/cpython-3.12.*-linux-x86_64-gnu $B/python
uv pip install --python $B/python/bin/python3.12 --break-system-packages \
    'oellm-eval[notsotiny] @ git+https://github.com/elliot-project/elliot-cli.git'
echo 'export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd):$PATH"' > $B/python/bin/activate
printf '%s\n' '#!/bin/bash' 'exec "$(dirname "$(readlink -f "$0")")/python/bin/python3.12" -c "from oellm.main import main; main()" "$@"' > $B/oellm-eval
chmod +x $B/oellm-eval

# Dataset, into the HF cache layout elliot-cli reads
HF_HOME=$B/hf_home $B/python/bin/hf download --repo-type dataset \
    HPAI-BSC/NotSoTiny-26-07-CVDP NotSoTiny-26-07-cvdp.jsonl

# Images: vLLM, and the scoring image (iverilog + yosys)
singularity pull $B/vllm.sif docker://vllm/vllm-openai:latest
singularity pull $B/eval.sif docker://ggcr0/turtle-eval:2.3.4

rsync -aP $B/ <user>@transfer1.bsc.es:~/elliot-mn5/
```

Use `$B/oellm-eval`, not `python/bin/oellm-eval`: the latter hard-codes this
machine's path.

## 2. Run (MN5)

One job serves the model with vLLM and runs elliot-cli against it on the same
node (`--local`). Submit it with `sbatch notsotiny.sbatch`:

```bash
#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=acc_debug
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=02:00:00

set -e
E=$HOME/elliot-mn5
MODEL=/gpfs/.../Qwen3.8-27B   # served under this path; also passed to --models

module load singularity

singularity exec --nv $E/vllm.sif vllm serve $MODEL \
    --tensor-parallel-size 4 \
    --reasoning-parser qwen3 \
    --language-model-only &
VLLM_PID=$!
trap 'kill $VLLM_PID' EXIT
until curl -sf localhost:8000/health; do sleep 10; done

export OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=DUMMY
export ACCOUNT=<account> QOS=acc_debug
export EVAL_BASE_DIR=$E EVAL_OUTPUT_DIR=$E/evals HF_HOME=$E/hf_home
export NOTSOTINY_EVAL_SIF=$E/eval.sif
export NOTSOTINY_SHUTTLES=ttsky26a

$E/oellm-eval schedule \
    --models $MODEL \
    --task-groups notsotiny-26-07 \
    --venv-path $E/python \
    --local
```

- GPU jobs need at least 20 CPUs per GPU, and a `--qos`.
- `acc_debug` stops jobs at 2 hours. Answers are saved as they arrive, so if a
  job times out, submit it again: it continues where it stopped.
- Results land in `$E/evals/`, answers in `$E/evals/notsotiny/`; read the
  results with `oellm-eval collect`.
