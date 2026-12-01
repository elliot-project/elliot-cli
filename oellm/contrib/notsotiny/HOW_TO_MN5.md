# NotSoTiny on MareNostrum 5

MN5 login nodes have no internet; so it might get tricky to run `elliot-cli` inside a login node (as the project requires).

## 1. Prepare (on a machine with internet)

Build a dir with:

```
elliot-mn5/
├── venv/       # Python 3.12 with elliot-cli (`oellm-eval[notsotiny]`)
├── hf_home/    # the dataset (below)
├── vllm.sif    # vLLM
└── eval.sif    # iverilog + yosys: singularity pull eval.sif docker://ggcr0/turtle-eval:2.3.4
```

Either release (or both) goes into `hf_home/`:

```bash
export HF_HOME=$PWD/elliot-mn5/hf_home
hf download --repo-type dataset HPAI-BSC/NotSoTiny-26-07-CVDP NotSoTiny-26-07-cvdp.jsonl
hf download --repo-type dataset HPAI-BSC/NotSoTiny-25-12-CVDP NotSoTiny-25-12-cvdp.jsonl
```

Copy `elliot-mn5/` to your MN5 home.

## 2. Run (one job)

In a single job on an `acc` node:

1. Serve the model with vLLM and wait until it answers.
2. Point elliot-cli at it and at the files in `elliot-mn5/`.
3. Run `oellm-eval schedule` with `--local`, so the evaluation runs inside the
   same job, next to the server.

```bash
MODEL=/gpfs/.../Qwen3.8-27B   # your model weights

singularity exec --nv $HOME/elliot-mn5/vllm.sif vllm serve $MODEL \
    --tensor-parallel-size 4 \
    --reasoning-parser qwen3 \
    --language-model-only &

# wait until http://localhost:8000/health answers

export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY=DUMMY
export NOTSOTINY_EVAL_SIF=$HOME/elliot-mn5/eval.sif
export NOTSOTINY_SHUTTLES=ttgf26b
export HF_HOME=$HOME/elliot-mn5/hf_home

# MN5 settings elliot-cli requires
export ACCOUNT=<account>
export QOS=acc_debug
export EVAL_BASE_DIR=$HOME/elliot-mn5
export EVAL_OUTPUT_DIR=$HOME/elliot-mn5/evals   # results go here

$HOME/elliot-mn5/venv/bin/oellm-eval schedule \
    --models $MODEL \
    --task-groups notsotiny-26-07 \
    --venv-path $HOME/elliot-mn5/venv \
    --local
```

Notes:

- GPU jobs need a `--qos` and at least 20 CPUs per GPU.
