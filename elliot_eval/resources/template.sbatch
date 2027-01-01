#!/bin/bash
#SBATCH --job-name=elliot-eval
#SBATCH --time={time_limit}
#SBATCH --gres=gpu:$GPUS_PER_NODE
#SBATCH --mem={slurm_mem}
#SBATCH --output={log_dir}/%x-%A-%a.out
#SBATCH --partition=$PARTITION
#SBATCH --account=$ACCOUNT
#SBATCH --qos=$QOS
#SBATCH --cpus-per-task=$CPUS_PER_TASK
#SBATCH --error={log_dir}/%x-%A-%a.err
#SBATCH --array=0-{array_limit}%{max_array_len}
#SBATCH --nodes=$NODES
#SBATCH --ntasks-per-node=1
#SBATCH --nodelist=$NODELIST


CSV_PATH="{csv_path}"
NUM_JOBS={num_jobs}
TOTAL_EVALS={total_evals}
# Exported so contrib suite plugins (which spawn their own Python subprocesses
# via elliot_eval.contrib.dispatch) can read it from os.environ.  Built-in suites
# below still interpolate $LIMIT directly into their CLI flags.
export LIMIT="{limit}"
# Non-empty only when every sample should be saved. Full sample dumps are
# large, so this stays off unless explicitly requested.
export LOG_SAMPLES="{log_samples}"
# Quantization request ("4bit" / "8bit" / empty). HF-style engines receive it
# via --model_args below; contrib plugins may opt in by reading this variable.
export ELLIOT_QUANTIZATION="{quantization}"
# The same under its old name, for plugins written before the rename.
export OELLM_QUANTIZATION="$ELLIOT_QUANTIZATION"
# Non-empty => pass --trust_remote_code to lm_eval (dataset-side trust).
LM_EVAL_TRC="{lm_eval_trc}"
LM_EVAL_MODEL="{lm_eval_model}"
VENV_PATH="{venv_path}"
# Resolve relative --venv-path once up front so suites that cd to another workdir
# (evalchemy, AudioBench) still find python/accelerate on PATH.
if [ -n "$VENV_PATH" ] && [ -d "$VENV_PATH" ]; then
    VENV_PATH="$(cd "$VENV_PATH" && pwd)"
fi
# CUDA_MODULE is cluster-specific (clusters.yaml); empty on clusters whose
# venv/conda env already bundles its own nvcc, or that use a different
# module name for it.
CUDA_MODULE="$CUDA_MODULE"
if [ -n "$VENV_PATH" ] && [ -n "$CUDA_MODULE" ] && command -v module >/dev/null 2>&1; then
    module load "$CUDA_MODULE" 2>/dev/null || true
fi
LM_EVAL_INCLUDE_PATH="{lm_eval_include_path}"
LMMS_EVAL_INCLUDE_PATH="{lmms_eval_include_path}"
LM_EVAL_BATCH_SIZE="{lm_eval_batch_size}"
LIGHTEVAL_CUSTOM_TASKS="{lighteval_custom_tasks}"
TASKS_PER_JOB={tasks_per_job}
JUDGEARENA_ARGS=({judgearena_args})
export JUDGEARENA_DATA={judgearena_data}

# Compute nodes are air-gapped — every dataset must be cache-resolved.
export HF_HOME=$HF_HOME
# The cache the pre-download filled: an exported HF_DATASETS_CACHE, else the default.
export HF_DATASETS_CACHE="${{HF_DATASETS_CACHE:-$HF_HOME/datasets}}"
export HF_HUB_OFFLINE={hf_hub_offline}
# HF_DATASETS_OFFLINE covers `dl_manager.download(arbitrary_url)` (external
# image/video hosts) which HF_HUB_OFFLINE does not.
export HF_DATASETS_OFFLINE={hf_hub_offline}
# lmms-eval auto-redirects "remote" (GPFS/Lustre) caches to a node-local
# /tmp by default; set this to force it to use the shared cache instead.
# See lmms_eval/api/task.py::_resolve_hf_datasets_cache_dir.
export LMMS_EVAL_DATASETS_CACHE="$HF_DATASETS_CACHE"

# lm-eval's code tasks (mbpp, humaneval) run the generated code, which needs
# --confirm_run_unsafe_code and, for HF's code_eval metric, this variable.
export HF_ALLOW_CODE_EVAL=1
export HF_XET_CACHE="$HF_HOME/xet_cache"
export TRITON_CACHE_DIR="$HF_HOME/triton_cache"

# lm-eval keeps request caches inside its own install directory, which is
# read-only in the container. Point it at the shared cache instead.
export LM_HARNESS_CACHE_PATH="$HF_HOME/lm_eval"
mkdir -p "$LM_HARNESS_CACHE_PATH"

# lm-eval only caches with --cache_requests, which stays opt-in: set
# CACHE_REQUESTS=true to enable it, or =refresh to rebuild entries after editing
# a task YAML (the cache key covers task, shots and tokenizer, but not the task
# definition). Leaving it off keeps --limit runs fast -- lm-eval ignores --limit
# while building contexts whenever caching is on.

# Path to the shared Singularity image that contains all runtime deps (container mode)
export EVAL_SIF_PATH="$EVAL_BASE_DIR/$EVAL_CONTAINER_IMAGE"

export MIOPEN_USER_DB_PATH="/tmp/$USER-miopen-${{SLURM_JOB_ID:-$$}}"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
# vLLM JIT-builds flashinfer's sampling kernel into one shared ~/.cache dir on every
# engine start; packed rows / parallel array tasks race on it ("invalid ELF
# header", "file too short"). The PyTorch sampler gives the same sampling.
export VLLM_USE_FLASHINFER_SAMPLER="${{VLLM_USE_FLASHINFER_SAMPLER:-0}}"
mkdir -p "$MIOPEN_USER_DB_PATH"

# Multi-node vLLM: rendered "1" only when the vllm lmms-eval adapter is the
# scheduled suite AND NODES>1 (set by the scheduler, elliot_eval/scheduler.py).
# lmms-eval's own vLLM backend (lmms_eval/models/simple/vllm.py) detects a
# torch.distributed multi-process launch via Accelerator() and switches
# vLLM to distributed_executor_backend="external_launcher" automatically —
# no separate cluster manager needed, no extra dependency. Launch mechanics
# (srun + torch.distributed.run, MASTER_ADDR from scontrol, NCCL timeouts)
# copied from this repo's own proven eval_multinode.sh (different cluster,
# 8 nodes). Earlier versions of this block used a Ray bootstrap, then
# `accelerate launch` — both hung indefinitely on cross-node networking on
# JUPITER's GH200 nodes (Ray: actor placement never got GPUs loaded;
# accelerate: a c10d client-socket probe failed with errno 97 before
# rendezvous). Going straight to torchrun (what accelerate wraps anyway)
# matches eval_multinode.sh exactly, in case the extra accelerate layer was
# the actual problem.
VLLM_MULTINODE="{vllm_multinode}"
VLLM_NOTHINK_CHAT_TEMPLATE="{vllm_nothink_chat_template}"
if [ "$VLLM_MULTINODE" = "1" ] && [ -z "$VENV_PATH" ]; then
    echo "[error] multi-node vLLM requires --venv-path (torchrun needs it on PATH; container mode unsupported)."
    exit 1
fi
if [ "$VLLM_MULTINODE" = "1" ]; then
    export PATH="$VENV_PATH/bin:$PATH"
    export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    export MASTER_PORT="${{MASTER_PORT:-29500}}"
    export NCCL_BLOCKING_WAIT=1
    export NCCL_TIMEOUT=18000000
    echo "Multi-node vLLM: MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT across $SLURM_JOB_NUM_NODES nodes"
fi

# Single-node vLLM GPU packing: on an exclusive partition (e.g. JUPITER's
# booster) every array task reserves a full GPUS_PER_NODE-GPU node whether
# it needs it or not. If tensor_parallel_size evenly divides GPUS_PER_NODE,
# run that many lmms_eval:vllm rows concurrently per array task (each pinned
# to its own CUDA_VISIBLE_DEVICES slice) instead of one row at a time with
# the rest of the node idle. Falls back to 1 (current sequential behavior)
# when it doesn't divide evenly, or for every other suite.
_vllm_tp={vllm_tp}
_vllm_tp=${{_vllm_tp:-1}}
VLLM_PACK_SIZE=1
if [ -n "$_vllm_tp" ] && [ "$_vllm_tp" -gt 0 ] && [ $(($GPUS_PER_NODE % _vllm_tp)) -eq 0 ]; then
    VLLM_PACK_SIZE=$(($GPUS_PER_NODE / _vllm_tp))
fi

# Background rows launched by the vLLM packing branch below; flushed every
# VLLM_PACK_SIZE rows and once more after the main loop for any remainder.
_VLLM_PIDS=()
_VLLM_ROW_DESC=()
_VLLM_OUT_DIR=()
_VLLM_OUT_PAT=()
_VLLM_EVAL_TASKS=()
_vllm_flush_batch() {{
    local i pid rc_i
    for i in "${{!_VLLM_PIDS[@]}}"; do
        wait "${{_VLLM_PIDS[$i]}}"
        rc_i=$?
        if [ "$rc_i" -ne 0 ]; then
            FAILED_ROWS=$((FAILED_ROWS + ${{_VLLM_EVAL_TASKS[$i]}}))
            echo "[error] ${{_VLLM_ROW_DESC[$i]}} exited with status $rc_i"
        elif [ -n "${{_VLLM_OUT_DIR[$i]}}" ] && [ -z "$(find "${{_VLLM_OUT_DIR[$i]}}" -type f -name "${{_VLLM_OUT_PAT[$i]}}" 2>/dev/null | head -n 1)" ]; then
            FAILED_ROWS=$((FAILED_ROWS + ${{_VLLM_EVAL_TASKS[$i]}}))
            echo "[error] ${{_VLLM_ROW_DESC[$i]}} exited 0 but wrote no result"
        else
            echo "Evaluation finished (GPU-packed): ${{_VLLM_ROW_DESC[$i]}}"
        fi
    done
    _VLLM_PIDS=()
    _VLLM_ROW_DESC=()
    _VLLM_OUT_DIR=()
    _VLLM_OUT_PAT=()
    _VLLM_EVAL_TASKS=()
}}

echo "Running eval on $CSV_PATH with $NUM_JOBS array jobs distributing $TOTAL_EVALS evaluations"
echo "hostname: "`hostname`
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_JOB_ID"
echo "SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID"

if [ "$TOTAL_EVALS" -lt 1 ]; then
    echo "No evaluations to run. Exiting."
    exit 0
fi

# Calculate how many evaluations each array job should handle
EVALS_PER_JOB=$(((TOTAL_EVALS + NUM_JOBS - 1) / NUM_JOBS))

START_INDEX=$((SLURM_ARRAY_TASK_ID * EVALS_PER_JOB + 1))
END_INDEX=$(((SLURM_ARRAY_TASK_ID + 1) * EVALS_PER_JOB))

if [ "$END_INDEX" -gt "$TOTAL_EVALS" ]; then
    END_INDEX=$TOTAL_EVALS
fi

echo "This job (array task $SLURM_ARRAY_TASK_ID) will process evaluations from index $START_INDEX to $END_INDEX."
echo "Each array job handles approximately $EVALS_PER_JOB evaluations."

if [ "$START_INDEX" -gt "$END_INDEX" ]; then
    echo "No evaluations for this job to run. Exiting."
    exit 0
fi

# Use `tail` and `head` to slice the tab-separated manifest for the tasks assigned to this job.
# The +1 on START_INDEX accounts for the header row.
# Collapse adjacent rows that share a model, shot count and lm_eval suite into
# a single row whose task field is a comma-separated list. lm_eval loads the
# model once per invocation, so evaluating N tasks in one call replaces N model
# loads with one. TASKS_PER_JOB caps how many tasks share a call: lm_eval aborts
# the whole invocation if one task raises, so the cap bounds what a single
# failure takes down. Suites other than lm_eval pass through one row at a time.
# The output is tab-separated because a joined task list contains commas.
BATCH_ROWS_AWK='
    function flush() {{ if (tasks != "") print model, tasks, shots, suite }}
    {{
        gsub(/\r/, "")
        if ($1 == "") next
        row_suite = ($4 == "" ? "lm_eval" : $4)
        lowered = tolower(row_suite)
        batchable = (lowered == "lm_eval" || lowered == "lm-eval" || lowered == "lm-eval-harness")
        row_key = batchable ? ($1 SUBSEP $3) : ("unbatched" SUBSEP NR)
        if (row_key != key || count >= max_tasks) {{
            flush()
            key = row_key; model = $1; shots = $3; suite = row_suite; tasks = $2; count = 1
        }} else {{
            tasks = tasks "," $2; count++
        }}
    }}
    END {{ flush() }}
'

# Replaces the text $FROM with $TO, both taken literally.
REPLACE_AWK='
    BEGIN {{ from = ENVIRON["FROM"]; to = ENVIRON["TO"] }}
    {{
        line = ""
        while ((i = index($0, from)) > 0) {{
            line = line substr($0, 1, i - 1) to
            $0 = substr($0, i + length(from))
        }}
        print line $0
    }}
'

# Process substitution (not a pipe) keeps the loop in the current shell so
# FAILED_ROWS survives past `done` and the job can exit non-zero on failures.
FAILED_ROWS=0
READ_ROWS=0
while IFS=$'\t' read -r model_path task_path n_shot eval_suite
do
    rc=0
    # Strip CR (Windows line endings) from every field.
    model_path=${{model_path%$'\r'}}
    task_path=${{task_path%$'\r'}}
    n_shot=${{n_shot%$'\r'}}
    eval_suite=${{eval_suite:-lm_eval}}
    eval_suite=${{eval_suite%$'\r'}}

    # Skip empty lines
    if [ -z "$model_path" ]; then
        continue
    fi

    # Number of jobs.tsv rows this line stands for; a batched lm_eval call lists several.
    EVAL_TASKS=$(( $(echo "$task_path" | tr -cd ',' | wc -c) + 1 ))
    READ_ROWS=$((READ_ROWS + EVAL_TASKS))

    echo "----------------------------------------------------"
    echo "Starting evaluation for:"
    echo "  Model: $model_path"
    echo "  Task: $task_path"
    echo "  N-shot: $n_shot"
    echo "  Suite: $eval_suite"
    echo "----------------------------------------------------"

    # Build bind paths: always mount the shared eval directory, and additionally
    # bind the directory that contains the model checkpoint when the path exists
    BIND_PATHS="$EVAL_BASE_DIR:$EVAL_BASE_DIR,$HF_HOME:$HF_HOME,$HF_DATASETS_CACHE:$HF_DATASETS_CACHE${{LM_EVAL_INCLUDE_PATH:+,$$LM_EVAL_INCLUDE_PATH:$$LM_EVAL_INCLUDE_PATH}}${{LIGHTEVAL_CUSTOM_TASKS:+,$$LIGHTEVAL_CUSTOM_TASKS:$$LIGHTEVAL_CUSTOM_TASKS}}"

    if [ -e "$model_path" ]; then
        # If the model_path is a file, bind its parent directory; otherwise bind the dir itself
        MODEL_DIR="$model_path"
        if [ ! -d "$MODEL_DIR" ]; then
            MODEL_DIR="$(dirname "$MODEL_DIR")"
        fi
        # Avoid adding duplicate bind if it is already covered by EVAL_BASE_DIR
        if [[ $MODEL_DIR != $EVAL_BASE_DIR* ]]; then
            BIND_PATHS="$BIND_PATHS,$MODEL_DIR:$MODEL_DIR"
        fi
    fi

    # When using --contain, provide a writable home for prediction caches
    SINGULARITY_HOME_ARG=""
    SINGULARITY_ENV_ARGS=""
    if [[ "$SINGULARITY_ARGS" == *"--contain"* ]]; then
        JOB_HOME="$EVAL_BASE_DIR/$USER/container_home/$SLURM_JOB_ID"
        mkdir -p "$JOB_HOME"
        SINGULARITY_HOME_ARG="--home $JOB_HOME"
        SINGULARITY_ENV_ARGS="--env HF_HOME=$HF_HOME --env HF_DATASETS_CACHE=$HF_DATASETS_CACHE --env HF_HUB_OFFLINE=$HF_HUB_OFFLINE --env HF_DATASETS_OFFLINE=$HF_DATASETS_OFFLINE --env TRANSFORMERS_OFFLINE=$TRANSFORMERS_OFFLINE --env NLTK_DATA=$NLTK_DATA --env LMMS_EVAL_DATASETS_CACHE=$LMMS_EVAL_DATASETS_CACHE --env LM_HARNESS_CACHE_PATH=$LM_HARNESS_CACHE_PATH --env HF_ALLOW_CODE_EVAL=1"
    fi

    GPU_DEVICES=$(seq -s, 0 $(($GPUS_PER_NODE - 1)))

    MULTI_GPU_FLAG=""
    if [ "$GPUS_PER_NODE" -gt 1 ]; then
        MULTI_GPU_FLAG="--multi-gpu"
    fi

    # Strip optional model-flags suffix ("regiondial_bench:vision_reasoner" → "regiondial_bench")
    suite_normalized=$(echo "${{eval_suite%%:*}}" | tr '[:upper:]' '[:lower:]')

    # Helper function to run Python commands in the appropriate environment
    # Optional per-row wall-clock bound: set ROW_TIMEOUT (GNU timeout
    # DURATION, e.g. "7200" or "2h") so a hung engine fails just its row
    # (exit 124) instead of consuming the slice's whole TIME_LIMIT. A batched
    # lm_eval call gets ROW_TIMEOUT once per task it evaluates.
    CALL_TIMEOUT="${{ROW_TIMEOUT:-}}"
    if [ -n "$CALL_TIMEOUT" ] && [ "$EVAL_TASKS" -gt 1 ]; then
        CALL_TIMEOUT=$(awk -v d="$CALL_TIMEOUT" -v n="$EVAL_TASKS" 'BEGIN {{
            if (d !~ /^[0-9]+([.][0-9]+)?[smhd]?$/) {{ print d; exit }}
            s = 1; if (d ~ /m$/) s = 60; else if (d ~ /h$/) s = 3600; else if (d ~ /d$/) s = 86400
            sub(/[smhd]$/, "", d); v = d * s * n; t = int(v); if (t < v) t++; print t }}')
    fi
    _maybe_timeout() {{
        if [ -n "$CALL_TIMEOUT" ]; then
            timeout --kill-after=60 "$CALL_TIMEOUT" "$@"
        else
            "$@"
        fi
    }}

    # stdin is redirected from /dev/null so no child can consume the CSV rows
    # feeding the enclosing while-read loop.
    run_python() {{
        if [ -n "$VENV_PATH" ]; then
            export PATH="$VENV_PATH/bin:$PATH"
            _maybe_timeout python "$@" < /dev/null
        else
            _maybe_timeout singularity exec $SINGULARITY_ARGS \
                $SINGULARITY_ENV_ARGS \
                $SINGULARITY_HOME_ARG \
                --bind "$BIND_PATHS" \
                $EVAL_SIF_PATH \
                env CUDA_VISIBLE_DEVICES=$GPU_DEVICES \
                python "$@" < /dev/null
        fi
    }}

    # Where the engine is expected to write its result, as a directory plus a
    # file-name pattern (lm_eval appends a timestamp to --output_path). A row
    # that exits 0 without producing a matching file counts as failed.
    EVAL_OUT_DIR=""
    EVAL_OUT_PAT=""

    # GPU-packed rows run in the background on one GPU slice each. Any other
    # row wants the whole node, so drain the packed rows still running first.
    _packed_row=""
    if [ "$suite_normalized" = evalchemy ] && [ "${{EVALCHEMY_MODEL:-hf}}" = vllm ]; then
        _packed_row=1
    elif [[ "$suite_normalized" =~ ^lmms[-_]eval$ && "${{eval_suite#*:}}" == vllm && "$VLLM_PACK_SIZE" -gt 1 ]]; then
        _packed_row=1
    elif [[ "$suite_normalized" =~ ^lm[-_]eval(-harness)?$ && "$LM_EVAL_MODEL" == vllm && "$VLLM_PACK_SIZE" -gt 1 ]]; then
        _packed_row=1
    fi
    if [ -z "$_packed_row" ] && [ "${{#_VLLM_PIDS[@]}}" -gt 0 ]; then
        _vllm_flush_batch
    fi

    case "$suite_normalized" in
        lm_eval|lm-eval|lm-eval-harness)
            echo
            echo "----------------------------------------------------"
            echo "lm_eval Execution"
            RUN_ID=$(openssl rand -hex 5)
            EVAL_OUT_DIR="{evals_dir}"
            EVAL_OUT_PAT="$RUN_ID*.json"
            # gpt-oss gets its own model args: lm-eval cuts its reasoning off at
            # the <|message|> token id instead of </think> (see scheduler.py).
            LM_EVAL_MODEL_ARGS={lm_eval_model_args}
            case "$(printf '%s' "$model_path" | tr '[:upper:]' '[:lower:]')" in
                *gpt-oss*) LM_EVAL_MODEL_ARGS={lm_eval_model_args_gpt_oss} ;;
            esac
            if [ "$LM_EVAL_MODEL" = vllm ] && [ -n "$_packed_row" ]; then
                _vllm_slot=${{#_VLLM_PIDS[@]}}
                _vllm_gpu_start=$((_vllm_slot * _vllm_tp))
                _vllm_gpu_devices=$(seq -s, $_vllm_gpu_start $((_vllm_gpu_start + _vllm_tp - 1)))
                (
                    if [ -n "$VENV_PATH" ]; then
                        export PATH="$VENV_PATH/bin:$PATH"
                        export CUDA_VISIBLE_DEVICES=$_vllm_gpu_devices
                        _maybe_timeout python -m lm_eval --model "$LM_EVAL_MODEL" \
                            --model_args "$LM_EVAL_MODEL_ARGS" \
                            --tasks "$task_path" \
                            --num_fewshot "$n_shot" \
                            --output_path "$EVAL_OUT_DIR/$RUN_ID.json" \
                            ${{LM_EVAL_TRC:+--trust_remote_code}} \
                            --confirm_run_unsafe_code \
                            ${{LM_EVAL_INCLUDE_PATH:+--include_path $$LM_EVAL_INCLUDE_PATH}} \
                            --batch_size "${{LM_EVAL_BATCH_SIZE:-auto}}" \
                            --write_out \
                            ${{CACHE_REQUESTS:+--cache_requests $CACHE_REQUESTS}} \
                            ${{LIMIT:+--limit $LIMIT}} \
                            ${{LOG_SAMPLES:+--log_samples}} {lm_eval_extra_flags} < /dev/null
                    else
                        _maybe_timeout singularity exec $SINGULARITY_ARGS \
                            $SINGULARITY_ENV_ARGS \
                            $SINGULARITY_HOME_ARG \
                            --bind "$BIND_PATHS" \
                            $EVAL_SIF_PATH \
                            env CUDA_VISIBLE_DEVICES=$_vllm_gpu_devices \
                            python -m lm_eval --model "$LM_EVAL_MODEL" \
                                --model_args "$LM_EVAL_MODEL_ARGS" \
                                --tasks "$task_path" \
                                --num_fewshot "$n_shot" \
                                --output_path "$EVAL_OUT_DIR/$RUN_ID.json" \
                                ${{LM_EVAL_TRC:+--trust_remote_code}} \
                                --confirm_run_unsafe_code \
                                ${{LM_EVAL_INCLUDE_PATH:+--include_path $$LM_EVAL_INCLUDE_PATH}} \
                                --batch_size "${{LM_EVAL_BATCH_SIZE:-auto}}" \
                                --write_out \
                                ${{CACHE_REQUESTS:+--cache_requests $CACHE_REQUESTS}} \
                                ${{LIMIT:+--limit $LIMIT}} \
                                ${{LOG_SAMPLES:+--log_samples}} {lm_eval_extra_flags} < /dev/null
                    fi
                ) &
                _VLLM_PIDS+=($!)
                _VLLM_ROW_DESC+=("$task_path ($eval_suite) for model=$model_path n_shot=$n_shot")
                _VLLM_OUT_DIR+=("$EVAL_OUT_DIR")
                _VLLM_OUT_PAT+=("$EVAL_OUT_PAT")
                _VLLM_EVAL_TASKS+=("$EVAL_TASKS")
                rc="__ASYNC__"
                if [ "${{#_VLLM_PIDS[@]}}" -ge "$VLLM_PACK_SIZE" ]; then
                    _vllm_flush_batch
                fi
            else
                run_python -m lm_eval --model "$LM_EVAL_MODEL" \
                    --model_args "$LM_EVAL_MODEL_ARGS" \
                    --tasks "$task_path" \
                    --num_fewshot "$n_shot" \
                    --output_path "$EVAL_OUT_DIR/$RUN_ID.json" \
                    ${{LM_EVAL_TRC:+--trust_remote_code}} \
                    --confirm_run_unsafe_code \
                    ${{LM_EVAL_INCLUDE_PATH:+--include_path $$LM_EVAL_INCLUDE_PATH}} \
                    --batch_size "${{LM_EVAL_BATCH_SIZE:-auto}}" \
                    --write_out \
                    ${{CACHE_REQUESTS:+--cache_requests $CACHE_REQUESTS}} \
                    ${{LIMIT:+--limit $LIMIT}} \
                    ${{LOG_SAMPLES:+--log_samples}} {lm_eval_extra_flags}
                rc=$?
            fi
            echo "----------------------------------------------------"
            ;;
        lighteval|light-eval)
            LIGHT_TASK="$task_path"

            if [[ -f "$LIGHT_TASK" ]]; then
                LIGHT_TASK_ARG="$LIGHT_TASK"
            else
                last_segment="${{LIGHT_TASK##*|}}"
                if [[ "$LIGHT_TASK" == *"|"* && "$last_segment" =~ ^[0-9]+$ ]]; then
                    if [[ -n "$n_shot" && "$last_segment" != "$n_shot" ]]; then
                        LIGHT_TASK_ARG="${{LIGHT_TASK%|*}}|$n_shot"
                    else
                        LIGHT_TASK_ARG="$LIGHT_TASK"
                    fi
                else
                    LIGHT_TASK_ARG="${{LIGHT_TASK}}|$n_shot"
                fi
            fi

            RUN_ID=$(openssl rand -hex 5)
            RESULTS_SUBDIR="{evals_dir}/$RUN_ID"
            EVAL_OUT_DIR="$RESULTS_SUBDIR"
            EVAL_OUT_PAT="*.json"

            # lighteval reuses cached answers without looking at the weights. It
            # keeps them in the user's home, which is often small, or inside the
            # folder of a local checkpoint. So each row gets an empty cache in the
            # output folder, which this user can write to, unlike a shared HF_HOME,
            # and a local checkpoint is passed as a folder of links to its files.
            LIGHT_CACHE="$EVAL_OUTPUT_DIR/lighteval_cache_$RUN_ID"
            mkdir -p "$RESULTS_SUBDIR" "$LIGHT_CACHE"
            # lighteval reports revision=main even for an unpinned model. Keep
            # the exact row here in case the same run requested both forms.
            printf '%s\t%s\t%s\n' "$model_path" "$task_path" "$n_shot" > "$RESULTS_SUBDIR/lighteval_job.tsv"
            LIGHT_MODEL="$model_path"
            if [ -d "$model_path" ]; then
                CHECKPOINT_DIR=$(CDPATH= cd "$model_path" && pwd)
                LIGHT_MODEL="$LIGHT_CACHE/$(basename "$CHECKPOINT_DIR")"
                mkdir "$LIGHT_MODEL"
                ln -s "$CHECKPOINT_DIR"/* "$LIGHT_MODEL/"
            fi

            if [ -n "$VENV_PATH" ]; then
                export PATH="$VENV_PATH/bin:$PATH"
                _maybe_timeout lighteval accelerate \
                    "model_name=$LIGHT_MODEL,{lighteval_trc}cache_dir=$LIGHT_CACHE,{additional_model_args}" \
                    "$LIGHT_TASK_ARG" \
                    --load-tasks-multilingual \
                    --custom-tasks "$$LIGHTEVAL_CUSTOM_TASKS" \
                    --output-dir "$RESULTS_SUBDIR" \
                    ${{LIMIT:+--max-samples $LIMIT}} \
                    ${{LOG_SAMPLES:+--save-details}} < /dev/null
            else
                _maybe_timeout singularity exec $SINGULARITY_ARGS \
                    $SINGULARITY_ENV_ARGS \
                    $SINGULARITY_HOME_ARG \
                    --bind "$BIND_PATHS" \
                    $EVAL_SIF_PATH \
                    env CUDA_VISIBLE_DEVICES=$GPU_DEVICES \
                    lighteval accelerate \
                        "model_name=$LIGHT_MODEL,{lighteval_trc}cache_dir=$LIGHT_CACHE,{additional_model_args}" \
                        "$LIGHT_TASK_ARG" \
                        --load-tasks-multilingual \
                        --custom-tasks "$$LIGHTEVAL_CUSTOM_TASKS" \
                        --output-dir "$RESULTS_SUBDIR" \
                        ${{LIMIT:+--max-samples $LIMIT}} \
                        ${{LOG_SAMPLES:+--save-details}} < /dev/null
            fi
            rc=$?

            # The results name the checkpoint, not its folder of links.
            if [ "$LIGHT_MODEL" != "$model_path" ]; then
                find "$RESULTS_SUBDIR" -type f -name "results_*.json" | while IFS= read -r _file; do
                    LC_ALL=C FROM="$LIGHT_MODEL" TO="$model_path" awk "$REPLACE_AWK" "$_file" > "$_file.tmp" &&
                        mv "$_file.tmp" "$_file"
                done
            fi
            rm -rf "$LIGHT_CACHE"
            ;;
        lmms_eval|lmms-eval)
            # lmms-eval is used for image/video/audio benchmarks.
            # Adapter class is encoded in eval_suite as "lmms_eval:<adapter>" by elliot_eval.runner.
            _lmms_adapter="${{eval_suite#*:}}"
            # Qwen3-VL and Qwen3.5-family models answer without thinking, as in
            # lm-eval runs: lmms-eval tasks allow short answers only, and with
            # thinking on the answer is cut off mid-thought. Qwen3.6 and Qwen3.8
            # think by default. To turn it on, set enable_thinking=True in
            # LMMS_MODEL_ARGS and raise max_new_tokens with --gen-kwargs.
            _lmms_row_args=""
            case "$_lmms_adapter" in
                qwen3_vl|qwen3_5|qwen3_6)
                    case ",${{LMMS_MODEL_ARGS:-}}," in
                        *,enable_thinking=*) ;;
                        *) _lmms_row_args=",enable_thinking=False" ;;
                    esac
                    ;;
                vllm)
                    # lmms-eval's vLLM backend does not accept enable_thinking=False via
                    # chat_template_kwargs, so Qwen3/3.5+ thinking models get the bundled
                    # no-think template per row (never leaking to other models in the same run).
                    if [ -n "$VLLM_NOTHINK_CHAT_TEMPLATE" ]; then
                        case "$(printf '%s' "$model_path" | tr '[:upper:]' '[:lower:]')" in
                            *qwen3*|*qwen3.5*|*qwen3_5*|*qwen3.6*|*qwen3.8*)
                                case ",${{LMMS_MODEL_ARGS:-}}," in
                                    *,chat_template=*|*,enable_thinking=True,*|*,enable_thinking=true,*) ;;
                                    *) _lmms_row_args=",chat_template=$VLLM_NOTHINK_CHAT_TEMPLATE" ;;
                                esac
                                ;;
                        esac
                    fi
                    ;;
            esac
            # lmms-eval's WenetSpeech and VoiceBench tasks set up an OpenAI judge
            # client as they load and stop without a key, although the ones named
            # here never call the judge. A placeholder lets them load; a real key
            # is kept.
            _lmms_placeholder_key=""
            case "$task_path" in
                wenet_speech_test_meeting|wenet_speech_test_net|voicebench_openbookqa|voicebench_advbench|voicebench_mmsu_*)
                    if [ -z "${{OPENAI_API_KEY:-}}" ]; then
                        export OPENAI_API_KEY="unused-placeholder"
                        _lmms_placeholder_key=1
                    fi
                    ;;
            esac
            # Whisper writes at most 448 tokens. When a task allows more, lmms-eval
            # hides Whisper's error and scores empty answers (WER 100), so these
            # tasks get the 440 that lmms-eval sets for AMI.
            _lmms_row_gen=""
            case "$_lmms_adapter:$task_path" in
                whisper:open_asr_*|whisper:voxpopuli_en)
                    _lmms_row_gen="max_new_tokens=440"
                    ;;
            esac
            OUTPUT_JSON="{evals_dir}/$(openssl rand -hex 5).json"
            # lmms-eval turns this path into a directory: <id>.json/<model>/<ts>_results.json
            EVAL_OUT_DIR="$OUTPUT_JSON"
            EVAL_OUT_PAT="*.json"

            # Device: all GPUs of the node (MPS for a --local run on macOS),
            # unless LMMS_MODEL_ARGS sets device_map. kimi_audio, minicpm_v and
            # qwen_vl stop on a device_map argument, and video_llava with
            # device_map=auto leaves the model on the CPU, so those four keep
            # their own defaults.
            _lmms_extra_args=""
            case ",${{LMMS_MODEL_ARGS:-}}," in
                *,device_map=*) ;;
                *)
                    case "$_lmms_adapter" in
                        kimi_audio|minicpm_v|qwen_vl|video_llava) ;;
                        *)
                            if [ "$(uname -s)" = "Darwin" ]; then
                                _lmms_extra_args=",device=mps,device_map=mps"
                            else
                                _lmms_extra_args=",device_map=auto"
                            fi
                            ;;
                    esac
                    ;;
            esac

            # Qwen2-VL / Qwen2.5-VL: cap frames-per-video to fit on a 64GB
            # A100. lmms-eval defaults to 32 which OOMs on long-form video
            # (EgoSchema, VideoMME). Image tasks ignore this flag.
            # Override via MAX_NUM_FRAMES env var on larger GPUs.
            if [[ "$_lmms_adapter" == "qwen2_vl" || "$_lmms_adapter" == "qwen2_5_vl" ]]; then
                _lmms_extra_args+=",max_num_frames=${{MAX_NUM_FRAMES:-8}}"
            fi

            # llava_onevision needs the model name; llava_vid stops on it
            if [ "$_lmms_adapter" = "llava_onevision" ]; then
                _lmms_extra_args+=",model_name=$(basename "$model_path")"
            fi

            # extra model arguments (comma-separated key=value) come last
            if [ -n "${{LMMS_MODEL_ARGS:-}}" ]; then
                _lmms_extra_args+=",${{LMMS_MODEL_ARGS:-}}"
            fi

            # vLLM owns its own request concurrency (tensor_parallel_size,
            # max_num_seqs in model_args); lmms-eval's --batch_size just
            # controls how many requests it hands to vLLM per call, which
            # defaults to 1 (strictly sequential) if left unset. Other
            # lmms-eval adapters (HF-backed) keep their existing default —
            # their memory profile per batched image differs and isn't
            # something we've tuned here.
            # "auto" (the LM_EVAL_BATCH_SIZE default elsewhere, meant for
            # lm_eval's own HF-based auto-batching) is NOT valid here:
            # lmms-eval's vLLM wrapper does `int(batch_size)` on it
            # (lmms_eval/models/simple/vllm.py) and crashes on the string.
            # LM_EVAL_BATCH_SIZE is always exported with a concrete value
            # (never unset) so a bash ${{VAR:-default}} alone can't catch
            # this — "auto" itself has to be coerced.
            _lmms_batch_size_args=()
            if [[ "$_lmms_adapter" == "vllm" ]]; then
                _vllm_batch_size="${{LM_EVAL_BATCH_SIZE:-64}}"
                if [ "$_vllm_batch_size" = "auto" ]; then
                    _vllm_batch_size=64
                fi
                _lmms_batch_size_args=(--batch_size "$_vllm_batch_size")
            fi

            if [[ "$_lmms_adapter" == "vllm" && "$VLLM_MULTINODE" == "1" ]]; then
                # One srun spanning the whole allocation, each rank running
                # torch.distributed.run (torchrun) directly — same pattern
                # as this repo's own eval_multinode.sh. torchrun spawns
                # GPUS_PER_NODE local processes per node; lmms-eval's VLLM
                # wrapper sees the resulting multi-process world and sets
                # vLLM's distributed_executor_backend=external_launcher
                # itself.
                _maybe_timeout srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
                    python -m torch.distributed.run \
                        --nnodes="$SLURM_JOB_NUM_NODES" \
                        --nproc_per_node="$GPUS_PER_NODE" \
                        --rdzv_id="$SLURM_JOB_ID" \
                        --rdzv_backend=c10d \
                        --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
                        -m lmms_eval \
                        --model "$_lmms_adapter" \
                        --model_args "{lmms_eval_model_args}$_lmms_row_args" \
                        --tasks "$task_path" \
                        --num_fewshot "$n_shot" \
                        --include_path "$LMMS_EVAL_INCLUDE_PATH" \
                        --output_path "$OUTPUT_JSON" \
                        "${{_lmms_batch_size_args[@]}}" \
                        ${{LOG_SAMPLES:+--log_samples}} \
                        ${{LIMIT:+--limit $LIMIT}} {lmms_eval_extra_flags} < /dev/null
                rc=$?
            elif [[ "$_lmms_adapter" == "vllm" && "$VLLM_PACK_SIZE" -gt 1 ]]; then
                # Pin this row to its own GPU slice and run it in the
                # background alongside up to VLLM_PACK_SIZE-1 other rows
                # sharing this node's otherwise-idle GPUs.
                _vllm_slot=${{#_VLLM_PIDS[@]}}
                _vllm_gpu_start=$((_vllm_slot * _vllm_tp))
                _vllm_gpu_devices=$(seq -s, $_vllm_gpu_start $((_vllm_gpu_start + _vllm_tp - 1)))
                (
                    if [ -n "$VENV_PATH" ]; then
                        export PATH="$VENV_PATH/bin:$PATH"
                        export CUDA_VISIBLE_DEVICES=$_vllm_gpu_devices
                        _maybe_timeout python -m lmms_eval \
                            --model "$_lmms_adapter" \
                            --model_args "{lmms_eval_model_args}$_lmms_row_args" \
                            --tasks "$task_path" \
                            --num_fewshot "$n_shot" \
                            --include_path "$LMMS_EVAL_INCLUDE_PATH" \
                            --output_path "$OUTPUT_JSON" \
                            "${{_lmms_batch_size_args[@]}}" \
                            ${{LOG_SAMPLES:+--log_samples}} \
                            ${{LIMIT:+--limit $LIMIT}} {lmms_eval_extra_flags} < /dev/null
                    else
                        _maybe_timeout singularity exec $SINGULARITY_ARGS \
                            $SINGULARITY_ENV_ARGS \
                            $SINGULARITY_HOME_ARG \
                            --bind $BIND_PATHS \
                            $EVAL_SIF_PATH \
                            env CUDA_VISIBLE_DEVICES=$_vllm_gpu_devices \
                            python -m lmms_eval \
                                --model "$_lmms_adapter" \
                                --model_args "{lmms_eval_model_args}$_lmms_row_args" \
                                --tasks "$task_path" \
                                --num_fewshot "$n_shot" \
                                --include_path "$LMMS_EVAL_INCLUDE_PATH" \
                                --output_path "$OUTPUT_JSON" \
                                "${{_lmms_batch_size_args[@]}}" \
                                ${{LOG_SAMPLES:+--log_samples}} \
                                ${{LIMIT:+--limit $LIMIT}} {lmms_eval_extra_flags} < /dev/null
                    fi
                ) &
                _VLLM_PIDS+=($!)
                _VLLM_ROW_DESC+=("$task_path ($eval_suite) for model=$model_path n_shot=$n_shot")
                _VLLM_OUT_DIR+=("$EVAL_OUT_DIR")
                _VLLM_OUT_PAT+=("$EVAL_OUT_PAT")
                _VLLM_EVAL_TASKS+=("$EVAL_TASKS")
                rc="__ASYNC__"
                if [ "${{#_VLLM_PIDS[@]}}" -ge "$VLLM_PACK_SIZE" ]; then
                    _vllm_flush_batch
                fi
            else
                run_python -m lmms_eval \
                    --model "$_lmms_adapter" \
                    --model_args "{lmms_eval_model_args}$_lmms_row_args" \
                    --tasks "$task_path" \
                    --num_fewshot "$n_shot" \
                    --include_path "$LMMS_EVAL_INCLUDE_PATH" \
                    --output_path "$OUTPUT_JSON" \
                    "${{_lmms_batch_size_args[@]}}" \
                    ${{LOG_SAMPLES:+--log_samples}} \
                    ${{LIMIT:+--limit $LIMIT}} {lmms_eval_extra_flags}
                rc=$?
            fi
            # remove the placeholder before the next row
            if [ -n "$_lmms_placeholder_key" ]; then
                unset OPENAI_API_KEY
            fi
            ;;
        evalchemy)
            EVALCHEMY_WORK_DIR="{evalchemy_dir}"
            RESULTS_SUBDIR="{evals_dir}/$(openssl rand -hex 5)"
            EVAL_OUT_DIR="$RESULTS_SUBDIR"
            EVAL_OUT_PAT="*"
            # Omit sample logging: evalchemy's chat benchmarks return no "samples"
            # key and eval.py then dies with KeyError after generating.
            if [ -n "$VENV_PATH" ] && [ -n "$_packed_row" ]; then
                # EVALCHEMY_MODEL=vllm: one GPU per row, packed like
                # lmms_eval:vllm rows. EVALCHEMY_VLLM_ARGS appends to
                # --model_args (e.g. max_model_len=40960).
                _vllm_gpu=${{#_VLLM_PIDS[@]}}
                (
                    export PATH="$VENV_PATH/bin:$PATH" CUDA_VISIBLE_DEVICES=$_vllm_gpu
                    cd "$EVALCHEMY_WORK_DIR" || exit 1
                    _maybe_timeout python -m eval.eval \
                        --model vllm \
                        --tasks "$task_path" \
                        --model_args "{evalchemy_model_args}${{EVALCHEMY_VLLM_ARGS:+,$EVALCHEMY_VLLM_ARGS}}" \
                        --batch_size "${{LM_EVAL_BATCH_SIZE:-auto}}" \
                        --output_path "$RESULTS_SUBDIR" \
                        ${{LIMIT:+--limit $LIMIT --debug}} < /dev/null
                ) &
                _VLLM_PIDS+=($!)
                _VLLM_ROW_DESC+=("$task_path ($eval_suite) for model=$model_path n_shot=$n_shot")
                _VLLM_OUT_DIR+=("$EVAL_OUT_DIR")
                _VLLM_OUT_PAT+=("$EVAL_OUT_PAT")
                _VLLM_EVAL_TASKS+=("$EVAL_TASKS")
                rc="__ASYNC__"
                if [ "${{#_VLLM_PIDS[@]}}" -ge "$GPUS_PER_NODE" ]; then
                    _vllm_flush_batch
                fi
            elif [ -n "$VENV_PATH" ]; then
                # Subshell: contain the cd so later rows keep the original cwd.
                (
                    export PATH="$VENV_PATH/bin:$PATH"
                    cd "$EVALCHEMY_WORK_DIR" || exit 1
                    # evalchemy passes --limit only to lm-eval tasks; its own benchmarks
                    # (MATH500, AIME24, ...) ignore it and shrink only under --debug
                    # No sample logging: evalchemy's benchmarks crash on it.
                    _maybe_timeout accelerate launch --num-processes "$GPUS_PER_NODE" --num-machines 1 \
                        $MULTI_GPU_FLAG -m eval.eval \
                        --model hf \
                        --tasks "$task_path" \
                        --model_args "{evalchemy_model_args}" \
                        --batch_size "${{LM_EVAL_BATCH_SIZE:-auto}}" \
                        --output_path "$RESULTS_SUBDIR" \
                        ${{LIMIT:+--limit $LIMIT --debug}} < /dev/null
                )
                rc=$?
            else
                echo "[error] evalchemy suite requires --venv-path (not supported in container mode)."
                rc=1
            fi
            ;;
        judgearena)
            mkdir -p "$JUDGEARENA_DATA"
            RESULTS_SUBDIR="{evals_dir}/$(openssl rand -hex 5)"
            mkdir -p "$RESULTS_SUBDIR"
            EVAL_OUT_DIR="$RESULTS_SUBDIR"
            EVAL_OUT_PAT="run-metadata.v1.json"

            JUDGEARENA_BIND_PATHS="$BIND_PATHS,$JUDGEARENA_DATA:$JUDGEARENA_DATA"

            if [ -n "$VENV_PATH" ]; then
                source "$VENV_PATH/bin/activate"
                _maybe_timeout judgearena \
                    "${{JUDGEARENA_ARGS[@]}}" \
                    --task "$task_path" \
                    --model.name "VLLM/$model_path" \
                    --run.result_folder "$RESULTS_SUBDIR" \
                    ${{LIMIT:+--generation.n_instructions $LIMIT}} < /dev/null
            else
                _maybe_timeout singularity exec $SINGULARITY_ARGS \
                    $SINGULARITY_ENV_ARGS \
                    $SINGULARITY_HOME_ARG \
                    --bind "$JUDGEARENA_BIND_PATHS" \
                    "$EVAL_SIF_PATH" \
                    env CUDA_VISIBLE_DEVICES=$GPU_DEVICES \
                        JUDGEARENA_DATA="$JUDGEARENA_DATA" \
                        HF_HOME="$HF_HOME" \
                        HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
                    judgearena \
                        "${{JUDGEARENA_ARGS[@]}}" \
                        --task "$task_path" \
                        --model.name "VLLM/$model_path" \
                        --run.result_folder "$RESULTS_SUBDIR" \
                        ${{LIMIT:+--generation.n_instructions $LIMIT}} < /dev/null
            fi
            rc=$?
            ;;
        *)
            # Contrib suite: dispatch to the Python plugin registry.
            _CONTRIB_OUTPUT="{evals_dir}/$(openssl rand -hex 5).json"
            EVAL_OUT_DIR="{evals_dir}"
            EVAL_OUT_PAT="${{_CONTRIB_OUTPUT##*/}}"
            _CONTRIB_DISPATCH=elliot_eval.contrib.dispatch
            # A venv set up before the rename has the package as oellm.
            if ! run_python -c "import elliot_eval" 2>/dev/null &&
                run_python -c "import oellm" 2>/dev/null; then
                _CONTRIB_DISPATCH=oellm.contrib.dispatch
            fi
            run_python -m "$_CONTRIB_DISPATCH" \
                --suite      "$eval_suite" \
                --model_path "$model_path" \
                --task       "$task_path" \
                --n_shot     "$n_shot" \
                --output_path "$_CONTRIB_OUTPUT"
            rc=$?
            ;;
    esac

    # A row counts as done only if the engine exited 0 and wrote a result.
    # Both halves matter: a container that fails to start and a missing venv
    # both exit 0 while producing nothing.
    # A batched lm_eval call covers every task in its list, so a failure leaves
    # all of them without a result.
    echo "----------------------------------------------------"
    if [ "$rc" = "__ASYNC__" ]; then
        # GPU-packed vLLM row: launched in the background, already queued
        # into _VLLM_PIDS above. Accounted for later by _vllm_flush_batch.
        echo "Queued (GPU-packed, async): $task_path ($eval_suite) for model=$model_path n_shot=$n_shot"
    elif [ "$rc" -ne 0 ]; then
        FAILED_ROWS=$((FAILED_ROWS + EVAL_TASKS))
        _timeout_note=""
        if [ "$rc" -eq 124 ]; then _timeout_note=" (ROW_TIMEOUT=${{ROW_TIMEOUT:-}} per task exceeded)"; fi
        echo "[error] $task_path ($eval_suite) exited with status $rc$_timeout_note for model=$model_path n_shot=$n_shot"
    elif [ -n "$EVAL_OUT_DIR" ] && [ -z "$(find "$EVAL_OUT_DIR" -type f -name "$EVAL_OUT_PAT" 2>/dev/null | head -n 1)" ]; then
        FAILED_ROWS=$((FAILED_ROWS + EVAL_TASKS))
        echo "[error] $task_path ($eval_suite) exited 0 but wrote no result to $EVAL_OUT_DIR/$EVAL_OUT_PAT for model=$model_path n_shot=$n_shot"
    else
        echo "Evaluation finished for model: $model_path"
    fi

done < <(tail -n +$((START_INDEX + 1)) "$CSV_PATH" | head -n $((END_INDEX - START_INDEX + 1)) | \
    awk -F '\t' -v max_tasks="$TASKS_PER_JOB" -v OFS='\t' "$BATCH_ROWS_AWK")

# Drain any GPU-packed vLLM rows still running (a partial batch smaller than
# VLLM_PACK_SIZE at the end of this array task's slice).
_vllm_flush_batch

# The loop simply ends when jobs.tsv is gone or shorter than it was at submission.
JOB_ROWS=$((END_INDEX - START_INDEX + 1))
if [ "$READ_ROWS" -lt "$JOB_ROWS" ]; then
    FAILED_ROWS=$((FAILED_ROWS + JOB_ROWS - READ_ROWS))
    echo "[error] found $READ_ROWS of this job's $JOB_ROWS evaluation(s) in $CSV_PATH"
fi

if [ "$FAILED_ROWS" -gt 0 ]; then
    echo "Job $SLURM_ARRAY_TASK_ID finished with $FAILED_ROWS failed evaluation(s)."
    exit 1
fi

echo "Job $SLURM_ARRAY_TASK_ID finished."
