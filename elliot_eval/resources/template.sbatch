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
VENV_PATH="{venv_path}"
LM_EVAL_INCLUDE_PATH="{lm_eval_include_path}"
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

# Neither harness caches under HF_HOME on its own. lighteval hardcodes
# ~/.cache/huggingface/lighteval and never reads HF_HOME, which fills the user's
# home directory and fails mid-run on clusters with a small home quota
# ("OSError: [Errno 122] Disk quota exceeded"). lm-eval keeps request caches
# inside its own install directory, which is read-only in the container. Point
# both at the shared cache instead.
export LIGHTEVAL_CACHE_DIR="$HF_HOME/lighteval"
export LM_HARNESS_CACHE_PATH="$HF_HOME/lm_eval"
mkdir -p "$LIGHTEVAL_CACHE_DIR" "$LM_HARNESS_CACHE_PATH"

# lighteval caches unconditionally; every row gets its own folder in
# LIGHTEVAL_CACHE_DIR (see the lighteval case below).
# lm-eval only caches with --cache_requests, which stays opt-in: set
# CACHE_REQUESTS=true to enable it, or =refresh to rebuild entries after editing
# a task YAML (the cache key covers task, shots and tokenizer, but not the task
# definition). Leaving it off keeps --limit runs fast -- lm-eval ignores --limit
# while building contexts whenever caching is on.

# Path to the shared Singularity image that contains all runtime deps (container mode)
export EVAL_SIF_PATH="$EVAL_BASE_DIR/$EVAL_CONTAINER_IMAGE"

export MIOPEN_USER_DB_PATH="/tmp/$USER-miopen-${{SLURM_JOB_ID:-$$}}"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
mkdir -p "$MIOPEN_USER_DB_PATH"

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

# Use `tail` and `head` to slice the CSV file for the tasks assigned to this job.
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

    # Number of jobs.csv rows this line stands for; a batched lm_eval call lists several.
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
            source "$VENV_PATH/bin/activate"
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
            run_python -m lm_eval --model hf \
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
            EVAL_OUT_PAT="*"

            # lighteval reuses cached answers without looking at the weights,
            # and it keeps the cache of a local checkpoint inside the checkpoint
            # folder. So each row starts with an empty cache, and a local
            # checkpoint is passed as a folder of links to its files: no answers
            # of older weights, and nothing written next to the weights.
            LIGHT_CACHE="$LIGHTEVAL_CACHE_DIR/run-$RUN_ID"
            mkdir -p "$RESULTS_SUBDIR" "$LIGHT_CACHE"
            LIGHT_MODEL="$model_path"
            if [ -d "$model_path" ]; then
                CHECKPOINT_DIR=$(CDPATH= cd "$model_path" && pwd)
                LIGHT_MODEL="$LIGHT_CACHE/$(basename "$CHECKPOINT_DIR")"
                mkdir "$LIGHT_MODEL"
                ln -s "$CHECKPOINT_DIR"/* "$LIGHT_MODEL/"
            fi

            if [ -n "$VENV_PATH" ]; then
                source "$VENV_PATH/bin/activate"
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

            run_python -m lmms_eval \
                --model "$_lmms_adapter" \
                --model_args "{lmms_eval_model_args}$_lmms_row_args" \
                --tasks "$task_path" \
                --num_fewshot "$n_shot" \
                --output_path "$OUTPUT_JSON" \
                ${{LIMIT:+--limit $LIMIT}} {lmms_eval_extra_flags}
            rc=$?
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
            if [ -n "$VENV_PATH" ]; then
                # Subshell: contain the cd so later rows keep the original cwd.
                (
                    source "$VENV_PATH/bin/activate"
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
    if [ "$rc" -ne 0 ]; then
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
    awk -F, -v max_tasks="$TASKS_PER_JOB" -v OFS='\t' "$BATCH_ROWS_AWK")

# The loop simply ends when jobs.csv is gone or shorter than it was at submission.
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
