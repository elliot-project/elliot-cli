import getpass
import json
import logging
import math
import os
import re
import shlex
import socket
import subprocess
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from string import Template

import pandas as pd

from elliot_eval import __version__
from elliot_eval.constants import EvaluationJob
from elliot_eval.core import DefaultHFAdapter, VLLMAdapter
from elliot_eval.env import cli_name, read_env
from elliot_eval.results import _collector_git_commit, _load_task_metrics
from elliot_eval.runner import EvalRunner
from elliot_eval.task_groups import (
    _build_task_suite_map,
    _collect_dataset_specs,
    _collect_hf_dataset_files,
    _collect_hf_model_repos,
    _expand_task_groups,
    _lookup_dataset_specs_for_tasks,
    _lookup_hf_dataset_files_for_tasks,
    _lookup_hf_model_repos_for_tasks,
    split_group_tokens,
)
from elliot_eval.utils import (
    _ensure_runtime_environment,
    _expand_local_model_paths,
    _load_cluster_env,
    _num_jobs_in_queue,
    _pre_download_datasets_from_specs,
    _pre_download_hf_dataset_files,
    _pre_download_hf_model_repos,
    _process_model_paths,
    _setup_logging,
    capture_third_party_output_from_kwarg,
    split_model_tokens,
)


def _resolve_hf_hub_offline(local: bool) -> int:
    """Value embedded in the generated eval script as HF_HUB_OFFLINE.

    ``COMPUTE_HF_HUB_OFFLINE`` (env or clusters.yaml) sets the compute-node
    policy explicitly. Otherwise ``--local`` runs follow the invoking shell's
    ``HF_HUB_OFFLINE`` (job and shell share a host), defaulting to online;
    SLURM jobs default to offline and ignore the shell's ``HF_HUB_OFFLINE`` —
    a login-node ``export HF_HUB_OFFLINE=0`` (needed there for pre-download)
    says nothing about the air-gapped workers, and leaking it made every
    dataset load retry the Hub until timeout.
    """
    raw = os.environ.get("COMPUTE_HF_HUB_OFFLINE")
    if (raw is None or str(raw).strip() == "") and local:
        raw = os.environ.get("HF_HUB_OFFLINE")
    if raw is not None and str(raw).strip() != "":
        try:
            return int(str(raw).strip())
        except ValueError:
            logging.warning("Invalid HF_HUB_OFFLINE value %r; using default", raw)
    return 0 if local else 1


def _resolve_slurm_mem() -> str:
    """Return the host-memory request for the generated SLURM job.

    Reads ``SLURM_MEM`` from the environment; falls back to ``96G``.  Can also
    be overridden per-invocation via ``--slurm-template-var``.
    """
    explicit_mem = os.environ.get("SLURM_MEM")
    if explicit_mem is not None and str(explicit_mem).strip() != "":
        return str(explicit_mem).strip()

    logging.warning("SLURM_MEM not set; falling back to default memory request '96G'.")
    return "96G"


def _resolve_lm_eval_batch_size(local: bool = False) -> str:
    """Return the ``--batch_size`` value for the lm_eval / evalchemy engines.

    ``auto`` asks lm_eval to search for the largest batch that fits, halving
    whenever CUDA raises OOM.  Without a GPU that OOM never arrives, so the
    search probes at ``max_batch_size`` (64) times the prompt length and can
    allocate tens of GB on a long-prompt task before the machine gives out.
    Local runs therefore get an explicit small batch; cluster runs keep
    ``auto``.  ``BATCH_SIZE`` overrides both.
    """
    fallback = "8" if local else "auto"
    batch_size = os.environ.get("BATCH_SIZE")
    if batch_size is not None and str(batch_size).strip() != "":
        batch_size_value = str(batch_size).strip()
        try:
            if int(batch_size_value) < 1:
                raise ValueError
        except ValueError:
            logging.warning(
                "Invalid BATCH_SIZE=%r; falling back to batch_size=%s.",
                batch_size,
                fallback,
            )
        else:
            return batch_size_value
    return fallback


def _resolve_log_samples() -> str:
    """``"1"`` (default) makes every engine save per-sample prompts and model
    outputs next to its results, so a surprising score can be traced back to
    actual answers without rerunning. ``LOG_SAMPLES=0`` turns it off (large
    5-shot tasks like mmlu write ~100 MB of samples)."""
    raw = os.environ.get("LOG_SAMPLES", "").strip().lower()
    return "" if raw in ("0", "false", "no", "off") else "1"


def _resolve_additional_model_args(local: bool = False) -> str:
    """Return model args for lighteval, defaulting to an explicit batch size.

    - if ``local`` is True: ``batch_size=1``
    - otherwise: ``batch_size=32``

    Override the entire string via ``MODEL_ARGS`` or just the batch size via
    ``BATCH_SIZE``.  Applied to the lighteval suite only.
    """
    explicit_model_args = os.environ.get("MODEL_ARGS")
    if explicit_model_args is not None and str(explicit_model_args).strip() != "":
        return str(explicit_model_args).strip()

    batch_size = os.environ.get("BATCH_SIZE")
    if batch_size is not None and str(batch_size).strip() != "":
        batch_size_value = str(batch_size).strip()
        try:
            if int(batch_size_value) < 1:
                raise ValueError
        except ValueError:
            fallback = "1" if local else "32"
            logging.warning(
                "Invalid BATCH_SIZE=%r; falling back to batch_size=%s",
                batch_size,
                fallback,
            )
            batch_size_value = fallback
    else:
        batch_size_value = "1" if local else "32"

    return f"batch_size={batch_size_value}"


def _probe_engine_versions(venv_path: str | None) -> dict[str, str]:
    """Best-effort versions of the score-relevant packages in the venv that
    will run the jobs, recorded into provenance.json. Venvs are per-user,
    per-cluster state that nothing else records — this is what makes a
    collected number traceable to the engine that produced it. Container
    mode returns {} (versions live in the image; its name is recorded
    separately)."""
    if not venv_path:
        return {}
    python_bin = Path(venv_path).expanduser() / "bin" / "python"
    if not python_bin.exists():
        return {}
    from elliot_eval.envcheck import probe_import

    versions: dict[str, str] = {}
    for module in ("lm_eval", "lighteval", "lmms_eval", "transformers", "torch"):
        ok, ver = probe_import(python_bin, module)
        if ok:
            versions[module] = ver
    return versions


def _cluster_setting_names() -> set[str]:
    """Names of all settings in clusters.yaml."""
    import yaml

    clusters = yaml.safe_load(
        (files("elliot_eval.resources") / "clusters.yaml").read_text()
    )
    return {
        key
        for section in (clusters or {}).values()
        if isinstance(section, dict)
        for key in section
        if key != "hostname_pattern"
    }


def _download_judgearena_tasks(
    tasks: list[str], *, venv_path: str | None, data_dir: Path
) -> None:
    """Download JudgeArena-owned inputs through the selected runtime."""
    if not tasks:
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["JUDGEARENA_DATA"] = str(data_dir)
    if hf_home := env.get("HF_HOME"):
        env["HF_DATASETS_CACHE"] = str(Path(hf_home) / "datasets")
    command = ["judgearena", "tasks", "download", *sorted(set(tasks))]

    if venv_path:
        executable = Path(venv_path) / "bin" / "judgearena"
        if not executable.exists():
            raise RuntimeError(
                f"JudgeArena is not installed in the selected environment: {executable}"
            )
        command[0] = str(executable)
    else:
        eval_base = Path(os.environ["EVAL_BASE_DIR"])
        hf_home = Path(os.environ["HF_HOME"])
        image = eval_base / os.environ["EVAL_CONTAINER_IMAGE"]
        binds = [eval_base, hf_home, data_dir]
        command = [
            "singularity",
            "exec",
            *shlex.split(os.environ.get("SINGULARITY_ARGS", "")),
            "--bind",
            ",".join(f"{path}:{path}" for path in binds),
            str(image),
            "env",
            f"JUDGEARENA_DATA={data_dir}",
            f"HF_HOME={hf_home}",
            f"HF_DATASETS_CACHE={hf_home / 'datasets'}",
            *command,
        ]

    subprocess.run(command, check=True, env=env)


# Where the reasoning text ends, so lm-eval cuts it off before scoring.
# Qwen3-style models close it with </think>, an ordinary token. gpt-oss opens
# its final answer with <|message|>, a special token that decoding drops, so
# lm-eval needs its token id (200008 in the gpt-oss tokenizer).
_THINK_END = "</think>"
_GPT_OSS_THINK_END = 200008
_LM_EVAL_SUITES = {"lm_eval", "lm-eval", "lm-eval-harness"}
_LMMS_EVAL_SUITES = {"lmms_eval", "lmms-eval"}
# The other suites run at full precision with --load-in-4bit too.
_QUANTIZATION_SUITES = _LM_EVAL_SUITES | _LMMS_EVAL_SUITES | {"evalchemy"}
# Engines that load a model with the options behind its name (``a/b,revision=x``).
_MODEL_OPTION_SUITES = _LM_EVAL_SUITES | {"lighteval", "light-eval", "evalchemy"}
# Names lm-eval accepts for the output limit in --gen_kwargs.
_MAX_TOKEN_KEYS = (
    "max_gen_toks",
    "max_new_tokens",
    "max_tokens",
    "max_completion_tokens",
)


def _new_run_dir(path: Path) -> Path:
    """Create *path*, or *path*-2, -3, ... when another submission already has it.

    The name ends in the second of the submission, and creating a folder either
    works or fails as a whole, so two submissions never end up in the same one.
    """
    run_dir, number = path, 1
    while True:
        try:
            run_dir.mkdir(parents=True)
            return run_dir
        except FileExistsError:
            number += 1
            run_dir = path.with_name(f"{path.name}-{number}")


def _parse_settings(value: str | dict | None, option: str) -> dict | None:
    """Settings given as a JSON object or key=value pairs; None when empty.

    Values are read as JSON where they can be (false, 8192, 0.6) and kept as
    text otherwise (high); True and False are accepted as Python writes them.
    """
    if isinstance(value, dict):
        return dict(value) or None
    text = (value or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            settings = json.loads(text)
        except ValueError as e:
            raise ValueError(f"{option}: not a valid JSON object ({e})") from None
        if not isinstance(settings, dict):
            raise ValueError(f"{option}: expected a JSON object")
        return settings or None
    settings = {}
    for part in text.split(","):
        key, sep, raw = (s.strip() for s in part.partition("="))
        if not sep or not key:
            raise ValueError(f"{option}: expected key=value pairs, got {part.strip()!r}")
        if raw.lower() in ("true", "false"):
            settings[key] = raw.lower() == "true"
            continue
        try:
            settings[key] = json.loads(raw)
        except ValueError:
            settings[key] = raw
    return settings


def _bash_double_quoted(text: str) -> str:
    """*text* as one double-quoted bash word, taken literally."""
    for ch in ("\\", '"', "`", "$"):
        text = text.replace(ch, "\\" + ch)
    return f'"{text}"'


def _lm_eval_chat_model_args(
    trust_remote_code: bool,
    quantization: str,
    settings: dict,
    think_end_token: str | int | None,
    vllm_args: dict | None = None,
) -> str:
    """lm-eval --model_args as JSON, the only form that carries chat_template_args."""
    args: dict = {"pretrained": "$model_path", "trust_remote_code": trust_remote_code}
    if vllm_args:
        args.update(vllm_args)
    if quantization:
        args[f"load_in_{quantization}"] = True
    # enable_thinking goes on its own: lm-eval checks think_end_token against
    # it, and its vLLM backend drops it from chat_template_args.
    chat = {k: v for k, v in settings.items() if k != "enable_thinking"}
    if chat:
        args["chat_template_args"] = chat
    if "enable_thinking" in settings:
        args["enable_thinking"] = settings["enable_thinking"]
    if think_end_token is not None:
        args["think_end_token"] = think_end_token
    # "$model_path" stays a bash variable, expanded per CSV row.
    return _bash_double_quoted(json.dumps(args)).replace("\\$model_path", "$model_path")


def _extract_vllm_tp(*model_args_strings: str) -> int:
    """Extract integer ``tensor_parallel_size`` from key=value or JSON model args.

    Handles both comma-separated ``tensor_parallel_size=2`` strings and
    JSON-encoded ``\"tensor_parallel_size\": 2`` strings produced when
    ``--chat-template-args`` is passed to ``lm_eval``. Defaults to 1.
    """
    for raw in model_args_strings:
        if not raw:
            continue
        match = re.search(r'tensor_parallel_size\\?"?\s*[=:]\s*(\d+)', raw)
        if match:
            val = int(match.group(1))
            if val > 0:
                return val
    return 1


@capture_third_party_output_from_kwarg("verbose")
def schedule_evals(
    models: str | None = None,
    tasks: str | None = None,
    task_groups: str | None = None,
    n_shot: int | list[int] | None = None,
    eval_csv_path: str | None = None,
    *,
    judgearena_kwargs: dict[str, object] | None = None,
    max_array_len: int = 128,
    tasks_per_job: int = 8,
    limit: int | None = None,
    log_samples: bool = False,
    verbose: bool = False,
    download_only: bool = False,
    dry_run: bool = False,
    skip_checks: bool = False,
    trust_remote_code: bool = True,
    venv_path: str | None = None,
    lm_eval_include_path: str | None = None,
    lighteval_custom_tasks: str | None = None,
    local: bool = False,
    slurm_template_var: str | None = None,
    allow_missing_judge: bool = False,
    nodelist: str | None = None,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    chat_template_args: str | dict | None = None,
    gen_kwargs: str | None = None,
) -> None:
    """
    Schedule evaluation jobs for a given set of models, tasks, and number of shots.

    Args:
        models: A string of comma-separated model paths or Hugging Face model identifiers.
            Attach a Hugging Face revision to its model, for example
            `a/b,revision=step3000,c/d` schedules two models. In a CSV, quote the
            model field when it contains a comma.
            For local paths:
            - If a directory contains `.safetensors` files directly, it will be treated as a single model
            - If a directory contains subdirectories with models (e.g., converted_checkpoints/),
              all models in subdirectories will be automatically discovered
            - For each model directory, if it has an `hf/iter_XXXXX` structure, all checkpoints will be expanded
            - This allows passing a single directory containing multiple models to evaluate them all
        tasks: A string of comma-separated task names or paths. The suite is
            taken from `task-groups.yaml`; unregistered tasks default to lm_eval.
            Requires `n_shot` to be provided.
        task_groups: A string of comma-separated task group names defined in `task-groups.yaml`.
            Each group expands into concrete (task, n_shots, suite) entries and sets its own shots;
            `n_shot` applies to `tasks` only. Given together, `tasks` and `task_groups` are both scheduled.
        n_shot: An integer or list of integers specifying the number of shots applied to `tasks`.
        eval_csv_path: A path to a CSV file containing evaluation data.
            Warning: exclusive argument. Cannot specify `models`, `tasks`, `task_groups`, or `n_shot` when `eval_csv_path` is provided.
        judgearena_kwargs: Extra JudgeArena CLI arguments as a JSON object.
            Use names such as `judge.model`. elliot-eval controls the task,
            candidate model, result folder, and optional sample limit.
        chat_template_args: Settings passed to the model's chat template
            (key=value pairs or a JSON object), e.g. "enable_thinking=false".
            Turns the chat template on; lm-eval tasks only.
        gen_kwargs: Generation settings passed to lm-eval and lmms-eval as
            --gen_kwargs, e.g. "max_gen_toks=4096,temperature=0.6". lmms-eval
            reads key=value pairs only.
        max_array_len: The maximum number of jobs to schedule to run concurrently.
            Warning: this is not the number of jobs in the array job. This is determined by the environment variable `QUEUE_LIMIT`.
        tasks_per_job: The maximum number of lm-eval-harness tasks evaluated by a single
            `lm_eval` call. Tasks that share a model and shot count are evaluated together
            so the model is loaded once instead of once per task. `lm_eval` fails the whole
            call if one task raises, so this caps how many tasks a single failure takes
            down; 1 restores one call per task.
        limit: If set, limit the number of samples per task (useful for quick testing).
            Passes --limit to lm_eval, --max_samples to lighteval, and
            --generation.n_instructions to JudgeArena. evalchemy's own benchmarks
            ignore the value: they get --debug, which runs a fixed subset (the first
            2 questions, 10 for LiveCodeBench).
        log_samples: Save per-sample results with --log_samples for lm-eval-harness
            and lmms-eval or --save-details for lighteval. Disabled by default.
            Evalchemy receives neither flag. lm-eval-harness always logs the
            first sample of each task with --write_out.
        download_only: If True, only download the datasets and models and exit.
        dry_run: If True, generate the SLURM script but don't submit it to the scheduler.
        skip_checks: If True, skip container image, model validation, and dataset pre-download checks for faster execution.
        trust_remote_code: If True, trust remote code when downloading datasets AND
            at eval time for lm_eval / lighteval / evalchemy (threaded through the
            adapter-rendered model args; previously hardcoded True at eval time).
            lmms-eval adapters manage their own loading. Default True. Workflow
            might fail if set to False.
        venv_path: Path to a Python virtual environment. If provided, evaluations run directly using
            this venv instead of inside a Singularity/Apptainer container.
        lm_eval_include_path: Path to a directory containing custom lm_eval task YAML definitions.
            Passed as --include_path to lm_eval. Defaults to the bundled custom_lm_eval_tasks
            directory shipped with the package.
        lighteval_custom_tasks: Path to a Python file of custom lighteval task definitions.
            Passed as --custom-tasks to lighteval. Defaults to the bundled
            custom_lighteval_tasks/reasoning/reasoning.py (multilingual GPQA Diamond).
        local: If True, run evaluations directly on the local machine using bash instead of
            submitting to SLURM. Requires --venv-path.
        slurm_template_var: JSON object of template variable overrides. Use exact env var names
            (PARTITION, ACCOUNT, GPUS_PER_NODE, SLURM_MEM). "TIME" overrides the time limit.
            Example: '{"PARTITION":"dev-g","ACCOUNT":"FOO","TIME":"02:00:00","GPUS_PER_NODE":2,"SLURM_MEM":"96G"}'
    """
    _setup_logging(verbose)

    if load_in_4bit and load_in_8bit:
        raise ValueError("load_in_4bit and load_in_8bit are mutually exclusive.")

    if local:
        if not venv_path:
            raise ValueError(
                "--local requires --venv-path. Provide a path to a Python virtual "
                "environment with lm_eval/lighteval installed."
            )
        local_output = str(Path.cwd() / "elliot-output")
        os.environ.setdefault("EVAL_BASE_DIR", local_output)
        os.environ.setdefault("EVAL_OUTPUT_DIR", local_output)
        os.environ.setdefault("QUEUE_LIMIT", "1")
        os.environ.setdefault("GPUS_PER_NODE", "1")
        os.environ.setdefault("PARTITION", "local")
        os.environ.setdefault("ACCOUNT", "local")
        os.environ.setdefault("EVAL_CONTAINER_IMAGE", "")
        os.environ.setdefault("SINGULARITY_ARGS", "")
        os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    else:
        _load_cluster_env()

    use_venv = venv_path is not None

    if not skip_checks:
        _ensure_runtime_environment(
            use_venv=use_venv,
            container_image=os.environ.get("EVAL_CONTAINER_IMAGE"),
            venv_path=venv_path,
        )
    else:
        logging.info("Skipping runtime environment check (--skip-checks enabled)")

    if isinstance(models, str):
        models = split_model_tokens(models)  # type: ignore

    if isinstance(tasks, str):
        tasks = [t.strip() for t in tasks.split(",") if t.strip()]  # type: ignore

    if isinstance(n_shot, int):
        n_shot = [n_shot]

    group_names: list[str] | None = None
    if task_groups:
        group_names = split_group_tokens(task_groups)

    eval_jobs: list[EvaluationJob] = []
    if eval_csv_path:
        if models or tasks or task_groups or n_shot:
            raise ValueError(
                "Cannot specify `models`, `tasks`, `task_groups`, or `n_shot` when `eval_csv_path` is provided."
            )
        df = pd.read_csv(eval_csv_path)
        required_cols = {"model_path", "task_path", "n_shot"}
        if not required_cols.issubset(df.columns):
            raise ValueError(
                f"CSV file must contain the columns: {', '.join(required_cols)}"
            )

        if "eval_suite" not in df.columns:
            df["eval_suite"] = "lm_eval"
        else:
            df["eval_suite"] = df["eval_suite"].fillna("lm_eval")

        eval_jobs.extend(
            [
                EvaluationJob(
                    model_path=row["model_path"],
                    task_path=row["task_path"],
                    n_shot=row["n_shot"],
                    eval_suite=row["eval_suite"],
                )
                for _, row in df.iterrows()
            ]
        )

    elif models:
        if tasks and not n_shot:
            raise ValueError("n_shot is required when specifying individual tasks.")
        if n_shot and group_names is not None and not tasks:
            raise ValueError(
                "n_shot applies to tasks only; task groups set their own shots "
                f"(see {cli_name()} list-tasks)."
            )
        if group_names is not None:
            expanded = _expand_task_groups(group_names)
            eval_jobs.extend(
                [
                    EvaluationJob(
                        model_path=model,
                        task_path=result.task,
                        n_shot=result.n_shot,
                        eval_suite=result.suite,
                    )
                    for model in models
                    for result in expanded
                ]
            )
        if tasks:
            # Look up each bare task name in the registered groups so
            # ``--tasks belebele_eng_Latn_cf`` (lighteval) or ``--tasks
            # regiondial_refcocog_all`` (contrib) get routed correctly.
            # Tasks not in any group default to lm_eval.
            task_suite_map = _build_task_suite_map()
            scheduled = {(j.model_path, j.task_path, j.n_shot) for j in eval_jobs}
            eval_jobs.extend(
                [
                    EvaluationJob(
                        model_path=model,
                        task_path=task,
                        n_shot=shot,
                        eval_suite=task_suite_map.get(task, "lm_eval"),
                    )
                    for model in models
                    for task in tasks
                    for shot in n_shot
                    if (model, task, shot) not in scheduled
                ]
            )

    # Refuse judge-required tasks without OPENAI_API_KEY (unless explicitly
    # opted out). Runs before any model download / SLURM work so the user
    # sees the failure immediately, not after a long pre-flight.
    from elliot_eval.utils import check_judge_llm_pre_flight

    check_judge_llm_pre_flight(
        {job.task_path for job in eval_jobs},
        allow_missing=allow_missing_judge,
    )

    expanded_eval_jobs = []
    for job in eval_jobs:
        local_model_paths = _expand_local_model_paths(job.model_path)
        if not local_model_paths:
            expanded_eval_jobs.append(job)
        else:
            for path in local_model_paths:
                expanded_eval_jobs.append(
                    EvaluationJob(
                        model_path=path,
                        task_path=job.task_path,
                        n_shot=job.n_shot,
                        eval_suite=job.eval_suite,
                    )
                )

    # Resolve eval_suite for each job: auto-detect lmms-eval adapter classes
    # and contrib suite model flags so users never set them manually.
    runner = EvalRunner()
    runner.prepare_jobs(expanded_eval_jobs)

    # Warn when a scheduled task has no declared primary metric —
    # collect_results then relies on METRIC_FALLBACK_KEYS, whose choice is
    # insertion-order-dependent for multi-filter engine outputs.
    _tm = _load_task_metrics()
    _unmapped_tasks = sorted(
        {
            str(j.task_path)
            for j in expanded_eval_jobs
            # collect keeps every metric JudgeArena reports, so it needs none.
            if str(j.task_path) not in _tm and str(j.eval_suite) != "judgearena"
        }
    )
    if _unmapped_tasks:
        _shown = ", ".join(_unmapped_tasks[:10])
        if len(_unmapped_tasks) > 10:
            _shown += f" (+{len(_unmapped_tasks) - 10} more)"
        logging.warning(
            f"No primary metric declared for: {_shown} — collect will use fallback "
            f"metric keys; add a metric: key to the task group in task-groups.yaml."
        )

    # Quantized loading: applied via --model_args for the HF-style
    # engines only. Never silent for the rest — a table mixing 4-bit and
    # full-precision rows is a comparability trap, so unsupported suites are
    # announced here and the choice is recorded in provenance.json.
    quantization = "4bit" if load_in_4bit else "8bit" if load_in_8bit else ""
    quantization_model_args = f",load_in_{quantization}=True" if quantization else ""
    if quantization:
        _unsupported = sorted(
            {
                str(j.eval_suite).split(":", 1)[0].strip().lower()
                for j in expanded_eval_jobs
            }
            - _QUANTIZATION_SUITES
        )
        if _unsupported:
            logging.warning(
                f"load_in_{quantization} applies to lm_eval/lmms_eval/evalchemy "
                f"only; rows for suite(s) {', '.join(_unsupported)} run at FULL "
                f"precision (contrib suites may opt in via the "
                f"ELLIOT_QUANTIZATION env var exported to the job)."
            )

    # Engine --model_args now come from the adapter layer (single source of
    # truth — template.sbatch receives only rendered strings; previously the
    # strings were hardcoded in bash and BaseModelAdapter was dead code).
    # "$model_path" stays a literal bash placeholder substituted per CSV row
    # on the compute node. trust_remote_code now genuinely governs eval time
    # for lm_eval / lighteval / evalchemy — it used to be hardcoded True.
    _lmms_adapters_in_run = {
        str(j.eval_suite).partition(":")[2]
        for j in expanded_eval_jobs
        if EvalRunner.canonical_name(str(j.eval_suite).partition(":")[0].lower())
        == "lmms_eval"
    }
    _adapter = DefaultHFAdapter(
        trust_remote_code=trust_remote_code, extra_args=quantization_model_args
    )
    lm_eval_model_args = _adapter.to_lm_eval_args()
    lmms_eval_model_args = _adapter.to_lmms_eval_args()
    evalchemy_model_args = _adapter.to_evalchemy_args()
    lm_eval_backend = (
        "vllm"
        if os.environ.get("LM_EVAL_BACKEND", "").strip().lower() == "vllm"
        else "hf"
    )
    _needs_vllm = "vllm" in _lmms_adapters_in_run or lm_eval_backend == "vllm"
    if _needs_vllm:
        if "vllm" in _lmms_adapters_in_run and _lmms_adapters_in_run != {"vllm"}:
            raise ValueError(
                "Cannot mix the 'vllm' lmms-eval adapter with other lmms-eval "
                f"adapters in one schedule call (got {sorted(_lmms_adapters_in_run)}). "
                "model_args are built once per run and shared by every CSV row — "
                "schedule vllm-routed models separately."
            )
        _vllm_chat_template = os.environ.get("VLLM_CHAT_TEMPLATE")
        _vllm_adapter = VLLMAdapter(
            trust_remote_code=trust_remote_code,
            tensor_parallel_size=int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "1")),
            gpu_memory_utilization=float(
                os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.9")
            ),
            max_num_seqs=int(os.environ.get("VLLM_MAX_NUM_SEQS", "512")),
            max_model_len=(
                int(os.environ["VLLM_MAX_MODEL_LEN"])
                if os.environ.get("VLLM_MAX_MODEL_LEN")
                else None
            ),
            max_new_tokens=int(os.environ.get("VLLM_MAX_NEW_TOKENS", "16")),
            chat_template=_vllm_chat_template,
            enforce_eager=os.environ.get("VLLM_ENFORCE_EAGER", "").strip().lower()
            in ("1", "true"),
            extra_args=quantization_model_args,
        )
        if "vllm" in _lmms_adapters_in_run:
            lmms_eval_model_args = _vllm_adapter.to_lmms_eval_args()
        if lm_eval_backend == "vllm":
            lm_eval_model_args = _vllm_adapter.to_lm_eval_args()
    lighteval_trc = "trust_remote_code=True," if trust_remote_code else ""

    # Chat template settings (thinking mode) and generation settings. lm-eval
    # takes chat template settings as JSON model args with --apply_chat_template.
    # The other suites can't take them here: lighteval at the pinned commit has
    # no such option, and most lmms-eval classes refuse arguments they don't
    # know, while these settings would reach every row of the run. The job
    # script runs lmms-eval's Qwen3 classes without thinking unless
    # LMMS_MODEL_ARGS sets enable_thinking. lmms-eval does take --gen-kwargs,
    # as key=value pairs only. Runs these options can't reach are refused.
    chat_settings = _parse_settings(chat_template_args, "--chat-template-args")
    gen_settings = (gen_kwargs or "").strip()
    lm_eval_model_args_gpt_oss = lm_eval_model_args
    lm_eval_extra_flags = ""
    # $_lmms_row_gen holds the settings the job script picks for a single row
    # (Whisper's token limit). lmms-eval reads one --gen_kwargs and takes the last
    # value of a key, so the user's settings follow in the same argument.
    lmms_eval_extra_flags = '${_lmms_row_gen:+--gen_kwargs "$_lmms_row_gen"}'
    if chat_settings or gen_settings:
        _suites = {
            str(j.eval_suite).split(":", 1)[0].strip().lower() for j in expanded_eval_jobs
        }
        if chat_settings and _suites - _LM_EVAL_SUITES:
            raise ValueError(
                "--chat-template-args works for lm-eval tasks only; this run also "
                f"has {', '.join(sorted(_suites - _LM_EVAL_SUITES))} tasks. "
                "Schedule those separately."
            )
        _other = sorted(_suites - _LM_EVAL_SUITES - _LMMS_EVAL_SUITES)
        if gen_settings and _other:
            raise ValueError(
                "--gen-kwargs works for lm-eval and lmms-eval tasks only; this run "
                f"also has {', '.join(_other)} tasks. Schedule those separately."
            )
        if gen_settings.startswith("{") and _suites & _LMMS_EVAL_SUITES:
            raise ValueError(
                "lmms-eval reads --gen-kwargs only as key=value pairs, e.g. "
                '"max_new_tokens=64,temperature=0"; this run has lmms-eval tasks.'
            )
    if chat_settings:
        thinking = chat_settings.get("enable_thinking")
        if thinking is not None and not isinstance(thinking, bool):
            raise ValueError(
                "--chat-template-args: enable_thinking must be true or false"
            )
        _vllm_chat_extras = None
        if lm_eval_backend == "vllm":
            _vllm_chat_extras = {
                "tensor_parallel_size": int(
                    os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "1")
                ),
                "gpu_memory_utilization": float(
                    os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.9")
                ),
            }
            if os.environ.get("VLLM_MAX_MODEL_LEN"):
                _vllm_chat_extras["max_model_len"] = int(os.environ["VLLM_MAX_MODEL_LEN"])
            if os.environ.get("VLLM_ENFORCE_EAGER", "").strip().lower() in (
                "1",
                "true",
            ):
                _vllm_chat_extras["enforce_eager"] = True
        lm_eval_model_args = _lm_eval_chat_model_args(
            trust_remote_code,
            quantization,
            chat_settings,
            _THINK_END if thinking else None,
            vllm_args=_vllm_chat_extras,
        )
        lm_eval_model_args_gpt_oss = _lm_eval_chat_model_args(
            trust_remote_code,
            quantization,
            chat_settings,
            _GPT_OSS_THINK_END,
            vllm_args=_vllm_chat_extras,
        )
        lm_eval_extra_flags = "--apply_chat_template"
        # JSON can't split "a/b,revision=x". Only ask lm-eval to merge a
        # second --model_args when the schedule includes model options.
        if any("," in str(job.model_path) for job in expanded_eval_jobs):
            lm_eval_extra_flags = (
                '--model_args "pretrained=$model_path" --apply_chat_template'
            )
        # A thinking model needs room to finish its reasoning. With the task's
        # own output limit (256 tokens unless the task sets one) the reasoning
        # is usually cut off before the answer and then scored as the answer.
        _reasoning = bool(thinking) or any(
            "gpt-oss" in str(j.model_path).lower() for j in expanded_eval_jobs
        )
        if _reasoning and not any(k in gen_settings for k in _MAX_TOKEN_KEYS):
            logging.warning(
                "Thinking is on, but --gen-kwargs sets no max_gen_toks. Tasks then "
                "use their own output limit (256 tokens unless the task sets one), "
                "which usually cuts the reasoning off before the answer, and the "
                "reasoning is scored as the answer. Set max_gen_toks with --gen-kwargs."
            )
    if gen_settings:
        _gen = _bash_double_quoted(gen_settings)
        lm_eval_extra_flags = f"{lm_eval_extra_flags} --gen_kwargs {_gen}".strip()
        lmms_eval_extra_flags = '--gen_kwargs "${_lmms_row_gen:+$_lmms_row_gen,}"' + _gen

    if not skip_checks:
        # Verify the runtime can actually execute the scheduled suites before
        # any network work: missing engines otherwise fail row-by-row on the
        # compute node hours later, and a version-pinned group (dclm-core-22)
        # on the wrong engine produces silently wrong scores.
        from elliot_eval.envcheck import check_scheduled_environment

        check_scheduled_environment(
            {job.eval_suite for job in expanded_eval_jobs},
            venv_path=venv_path,
            group_names=group_names,
            jobs={(str(job.task_path), job.n_shot) for job in expanded_eval_jobs},
        )

        hub_models: set[str | Path] = {
            job.model_path
            for job in expanded_eval_jobs
            if not Path(job.model_path).exists()
        }
        _revs = _process_model_paths(hub_models)
        # Defensive: tests/legacy callers may stub this with a non-dict.
        model_revisions = _revs if isinstance(_revs, dict) else {}
    else:
        model_revisions = {}
        logging.info(
            "Skipping model path processing and validation (--skip-checks enabled)"
        )

    df = pd.DataFrame(expanded_eval_jobs)

    if df.empty:
        logging.warning("No evaluation jobs to schedule.")
        return None

    # Lowercase the suite name only, preserve any ``:model_flags`` suffix
    # verbatim — contrib dispatch keys can be case-sensitive (e.g.
    # AudioBench's ``Qwen2-Audio-7B-Instruct`` is matched literally).
    def _lower_suite_only(s: str) -> str:
        if ":" in s:
            head, tail = s.split(":", 1)
            return f"{head.lower()}:{tail}"
        return s.lower()

    df["eval_suite"] = df["eval_suite"].map(_lower_suite_only)

    # awk reads raw tab-separated fields. Only model options may contain
    # commas: the runner joins task names with commas when batching them.
    for col in ("model_path", "task_path", "n_shot", "eval_suite"):
        invalid = r'["\t\n\r]' if col == "model_path" else r'[,"\t\n\r]'
        bad = df[df[col].astype(str).str.contains(invalid)]
        if not bad.empty:
            raise ValueError(
                f"{col} value {bad.iloc[0][col]!r} contains an unsupported delimiter"
            )

    engine = df["eval_suite"].str.split(":").str[0]
    bad = df[
        df["model_path"].astype(str).str.contains(",")
        & ~engine.isin(_MODEL_OPTION_SUITES)
    ]
    if not bad.empty:
        raise ValueError(
            f"{bad.iloc[0]['eval_suite']} can't take options such as revision= behind a "
            f"model name (got {bad.iloc[0]['model_path']!r}). Use a local checkpoint folder."
        )

    if limit and df["eval_suite"].eq("evalchemy").any():
        logging.warning(
            "evalchemy benchmarks ignore --limit %s and run their debug subset instead "
            "(the first 2 questions, 10 for LiveCodeBench).",
            limit,
        )
    judgearena_rows = df["eval_suite"].eq("judgearena")
    df.loc[judgearena_rows, "n_shot"] = 0

    judgearena_values = judgearena_kwargs or {}
    owned_args = {
        "config_path",
        "generation.n_instructions",
        "model.name",
        "run.result_folder",
        "task",
        "task_file",
    }
    conflicts = owned_args.intersection(judgearena_values)
    if conflicts:
        raise ValueError(
            "elliot-eval controls these JudgeArena arguments: "
            + ", ".join(sorted(conflicts))
        )

    if not skip_checks and judgearena_rows.any():
        local_models = set()
        for key in ("judge.model", "model.baseline"):
            model = judgearena_values.get(key)
            if isinstance(model, str) and model.startswith("VLLM/"):
                local_models.add(model.removeprefix("VLLM/"))
        if local_models:
            _process_model_paths(local_models)

    judgearena_cli_args: list[str] = []
    for key, value in judgearena_values.items():
        serialized = value if isinstance(value, str) else json.dumps(value)
        judgearena_cli_args.extend([f"--{key}", serialized])
    judgearena_args = shlex.join(judgearena_cli_args).replace("$", "$$")

    eval_base_dir = Path(os.environ.get("EVAL_BASE_DIR", os.environ["EVAL_OUTPUT_DIR"]))
    judgearena_data_path = Path(
        os.environ.get("JUDGEARENA_DATA", eval_base_dir / "judgearena-data")
    )
    judgearena_data = shlex.quote(str(judgearena_data_path)).replace("$", "$$")

    # Ensure that all datasets required by the tasks are cached locally to avoid
    # network access on compute nodes.
    if not skip_checks:
        # Extra --tasks next to groups need their data too.
        extra_tasks = sorted(set(tasks or [])) if group_names else []
        dataset_specs = []
        if group_names:
            dataset_specs = _collect_dataset_specs(group_names)
            staged = {(spec.repo_id, spec.subset) for spec in dataset_specs}
            dataset_specs += [
                spec
                for spec in _lookup_dataset_specs_for_tasks(extra_tasks)
                if (spec.repo_id, spec.subset) not in staged
            ]
        else:
            # Look up individual tasks in task groups registry
            all_tasks = df["task_path"].unique().tolist()
            dataset_specs = _lookup_dataset_specs_for_tasks(all_tasks)
            if not dataset_specs:
                logging.info(
                    "No dataset specs found for tasks; skipping dataset pre-download"
                )

        if dataset_specs:
            _pre_download_datasets_from_specs(
                dataset_specs, trust_remote_code=trust_remote_code
            )

        # Auxiliary model repos / dataset files declared by tasks must be
        # staged regardless of how the tasks were scheduled — task groups,
        # bare --tasks, or a --check re-schedule CSV — because compute
        # nodes run air-gapped (HF_HUB_OFFLINE=1).
        if group_names:
            hf_model_repos = _collect_hf_model_repos(group_names)
            hf_dataset_files = _collect_hf_dataset_files(group_names)
            hf_model_repos += [
                repo
                for repo in _lookup_hf_model_repos_for_tasks(extra_tasks)
                if repo not in hf_model_repos
            ]
            hf_dataset_files += [
                spec
                for spec in _lookup_hf_dataset_files_for_tasks(extra_tasks)
                if spec not in hf_dataset_files
            ]
        else:
            _all_task_names = df["task_path"].unique().tolist()
            hf_model_repos = _lookup_hf_model_repos_for_tasks(_all_task_names)
            hf_dataset_files = _lookup_hf_dataset_files_for_tasks(_all_task_names)
        if hf_model_repos:
            _pre_download_hf_model_repos(hf_model_repos)
        if hf_dataset_files:
            _pre_download_hf_dataset_files(hf_dataset_files)
        if judgearena_rows.any():
            _download_judgearena_tasks(
                df.loc[judgearena_rows, "task_path"].unique().tolist(),
                venv_path=venv_path,
                data_dir=judgearena_data_path,
            )
    else:
        logging.info("Skipping dataset pre-download (--skip-checks enabled)")

    if download_only:
        return None

    remaining_queue_capacity = (
        1 if local else int(os.environ.get("QUEUE_LIMIT", 250)) - _num_jobs_in_queue()
    )

    if remaining_queue_capacity <= 0 and not dry_run:
        logging.warning("No remaining queue capacity. Not scheduling any jobs.")
        return None

    logging.debug(
        f"Remaining capacity in the queue: {remaining_queue_capacity}. Number of "
        f"evals to schedule: {len(df)}."
    )

    # Build a descriptive directory name: {models}_{task_groups}_{timestamp}
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    model_names = "+".join(
        m.partition(",")[0].split("/")[-1].lower() for m in (models or [])
    )
    group_label = "+".join(g.lower() for g in (group_names or []))
    parts = [p for p in [model_names, group_label, timestamp] if p]
    evals_dir = _new_run_dir(Path(os.environ["EVAL_OUTPUT_DIR"]) / "_".join(parts))

    slurm_logs_dir = evals_dir / "slurm_logs"
    slurm_logs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = evals_dir / "jobs.csv"

    # Shuffle to spread fast and slow evaluations across array jobs. lm_eval rows
    # (any spelling) that share a model and shot count move as one group: the
    # job script evaluates adjacent ones in a single lm_eval call, so the model
    # loads once. Other suites run one row per call and are shuffled row by row.
    lm_eval_rows = df["eval_suite"].isin(["lm_eval", "lm-eval", "lm-eval-harness"])
    df["_batch"] = range(len(df))
    df.loc[lm_eval_rows, "_batch"] = -1
    batch_key = ["model_path", "n_shot", "_batch"]
    group_order = (
        df[batch_key]
        .drop_duplicates()
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
        .reset_index()
        .rename(columns={"index": "_group_rank"})
    )
    df = (
        df.merge(group_order, on=batch_key, how="left")
        .sort_values("_group_rank", kind="stable")
        .drop(columns=["_group_rank", "_batch"])
        .reset_index(drop=True)
    )
    logging.info(
        "Shuffled evaluation jobs for even load distribution across array workers"
    )

    # Keep jobs.csv for collect and existing consumers. The execution manifest
    # uses tabs so a comma inside a model spec stays in its own field.
    df.to_csv(csv_path, index=False)
    manifest_path = evals_dir / "jobs.tsv"
    df.to_csv(manifest_path, sep="\t", index=False)

    sbatch_template = (files("elliot_eval.resources") / "template.sbatch").read_text()

    total_evals = len(df)
    # max(1, …): with --dry-run the zero-capacity early-return above is skipped,
    # and a full queue would otherwise make this 0 (ZeroDivisionError below).
    actual_array_size = max(1, min(remaining_queue_capacity, total_evals))
    evals_per_job = max(1, int(math.ceil(total_evals / actual_array_size)))

    time_limit = os.environ.get("TIME_LIMIT", "12:00:00")

    # On low-QUEUE_LIMIT clusters many rows run serially inside one
    # wall-clock budget; without a per-row bound a single hung engine consumes
    # the rest of the slice invisibly.
    if evals_per_job > 1 and not os.environ.get("ROW_TIMEOUT"):
        logging.warning(
            f"{evals_per_job} evaluations run serially per array task under one "
            f"TIME_LIMIT={time_limit} with no per-row timeout — one hung row "
            f"consumes the rest of its slice. Set ROW_TIMEOUT (GNU timeout "
            f"duration, e.g. '7200' or '2h') to bound each row."
        )

    # Apply slurm_template_var overrides (JSON object)
    template_var_names: set[str] = set()
    if slurm_template_var:
        try:
            opts = json.loads(slurm_template_var)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"slurm_template_var must be a valid JSON object: {e}"
            ) from e
        if not isinstance(opts, dict):
            raise ValueError(
                "slurm_template_var must be a JSON object, e.g. "
                '{"PARTITION":"dev-g","ACCOUNT":"FOO","TIME":"02:00:00"}'
            )
        for key, value in opts.items():
            if key.upper() == "TIME":
                time_limit = str(value)
                logging.info(f"Using time limit override: {time_limit}")
            else:
                os.environ[key] = str(value)
                template_var_names.add(key)
                logging.info(f"Using slurm_template_var override: {key}={value}")

    if nodelist:
        os.environ["NODELIST"] = nodelist
        logging.info(f"Constraining job to nodelist: {nodelist}")

    # Multi-node vLLM: NODES (final value, after slurm_template_var overrides)
    # determines whether template.sbatch launches the vllm row via
    # `accelerate launch` across nodes instead of a plain single-process
    # call. lmms-eval's own VLLM wrapper detects the resulting multi-process
    # world via Accelerate and switches vLLM to
    # distributed_executor_backend="external_launcher" itself — nothing to
    # add to model_args here.
    _nodes_for_run = int(os.environ.get("NODES") or "1")
    vllm_multinode = "vllm" in _lmms_adapters_in_run and _nodes_for_run > 1
    if vllm_multinode:
        _gpus_per_node = int(os.environ.get("GPUS_PER_NODE") or "1")
        _tp = int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE") or "1")
        _expected_tp = _nodes_for_run * _gpus_per_node
        if _tp != _expected_tp:
            logging.warning(
                f"Multi-node vLLM: VLLM_TENSOR_PARALLEL_SIZE={_tp} does not match "
                f"NODES({_nodes_for_run}) * GPUS_PER_NODE({_gpus_per_node}) = "
                f"{_expected_tp}. vLLM will only use {_tp} GPU(s) across the "
                f"accelerate launch unless VLLM_TENSOR_PARALLEL_SIZE is set to "
                f"{_expected_tp}."
            )

    slurm_mem = _resolve_slurm_mem()
    additional_model_args = _resolve_additional_model_args(local)
    lighteval_custom_tasks_path = str(
        Path(
            lighteval_custom_tasks
            or os.environ.get("LIGHTEVAL_CUSTOM_TASKS")
            or str(
                files("elliot_eval.resources")
                / "custom_lighteval_tasks"
                / "reasoning"
                / "reasoning.py"
            )
        ).resolve()
    )

    logging.info("Evaluation planning:")
    logging.info(f"   Total evaluations: {total_evals}")
    logging.info(
        f"   Array size: {actual_array_size} (queue capacity: {remaining_queue_capacity})"
    )
    logging.info(f"   Evaluations per job: {evals_per_job}")
    logging.info(f"   Time limit: {time_limit}")
    logging.info(f"   Requested host memory: {slurm_mem}")

    # Run-provenance sidecar: schedule-time config, resolved model revisions,
    # and every knob that changes effective eval conditions. Picked up by
    # collect_results and embedded in the results JSON envelope (v1.2) so a
    # collected number can be traced back to its run.
    provenance = {
        "schema": 1,
        "created_at": timestamp,
        "hostname": socket.gethostname(),
        "submitted_by": read_env("SUBMITTED_BY")[1] or getpass.getuser(),
        "oellm_version": __version__,
        "scheduler_git_commit": _collector_git_commit(),
        "eval_suites": sorted({str(j.eval_suite) for j in expanded_eval_jobs}),
        "total_evals": total_evals,
        "array_size": actual_array_size,
        "time_limit": time_limit,
        "slurm_mem": slurm_mem,
        "lighteval_model_args": additional_model_args,
        "lighteval_custom_tasks": lighteval_custom_tasks_path,
        "max_num_frames": os.environ.get("MAX_NUM_FRAMES"),
        "lmms_model_args": os.environ.get("LMMS_MODEL_ARGS"),
        "limit": limit,
        "venv_path": venv_path,
        "hf_hub_offline": _resolve_hf_hub_offline(local),
        "log_samples": bool(log_samples),
        "quantization": quantization or None,
        "chat_template_args": chat_settings,
        "gen_kwargs": gen_settings or None,
        "row_timeout": os.environ.get("ROW_TIMEOUT"),
        "tasks_per_job": max(1, tasks_per_job),
        "trust_remote_code": trust_remote_code,
        "engine_model_args": {
            "lm_eval": lm_eval_model_args,
            "lmms_eval": lmms_eval_model_args,
            "evalchemy": evalchemy_model_args,
        },
        "vllm_multinode": vllm_multinode,
        "lm_eval_backend": lm_eval_backend,
        "nodes": _nodes_for_run,
        "model_revisions": model_revisions,
        "engine_versions": {} if skip_checks else _probe_engine_versions(venv_path),
        "container_image": None if venv_path else os.environ.get("EVAL_CONTAINER_IMAGE"),
    }
    (evals_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    logging.info(f"Run provenance: {evals_dir / 'provenance.json'}")

    sbatch_script = sbatch_template.format(
        csv_path=manifest_path,
        max_array_len=max_array_len,
        tasks_per_job=max(1, tasks_per_job),
        array_limit=actual_array_size - 1,  # Array is 0-indexed
        num_jobs=actual_array_size,  # This is the number of array jobs, not total evals
        total_evals=len(df),  # Pass the total number of evaluations
        log_dir=evals_dir / "slurm_logs",
        evals_dir=str(evals_dir / "results"),
        time_limit=time_limit,  # Dynamic time limit
        slurm_mem=slurm_mem,
        limit=limit if limit else "",  # Sample limit for quick testing
        log_samples="true" if log_samples else "",
        venv_path=venv_path or "",
        lm_eval_include_path=str(
            Path(
                lm_eval_include_path
                or os.environ.get("LM_EVAL_INCLUDE_PATH")
                or str(files("elliot_eval.resources") / "custom_lm_eval_tasks")
            ).resolve()
        ),
        lmms_eval_include_path=str(
            Path(
                os.environ.get("LMMS_EVAL_INCLUDE_PATH")
                or str(files("elliot_eval.resources") / "custom_lmms_eval_tasks")
            ).resolve()
        ),
        lighteval_custom_tasks=lighteval_custom_tasks_path,
        hf_hub_offline=_resolve_hf_hub_offline(local),
        additional_model_args=additional_model_args,
        evalchemy_dir=os.environ.get("EVALCHEMY_DIR", "/opt/evalchemy"),
        judgearena_args=judgearena_args,
        judgearena_data=judgearena_data,
        quantization=quantization,
        lm_eval_model=lm_eval_backend,
        lm_eval_model_args=lm_eval_model_args,
        lmms_eval_model_args=lmms_eval_model_args,
        lm_eval_model_args_gpt_oss=lm_eval_model_args_gpt_oss,
        lm_eval_extra_flags=lm_eval_extra_flags,
        lmms_eval_extra_flags=lmms_eval_extra_flags,
        evalchemy_model_args=evalchemy_model_args,
        lighteval_trc=lighteval_trc,
        lm_eval_trc="1" if trust_remote_code else "",
        lm_eval_batch_size=_resolve_lm_eval_batch_size(local),
        vllm_multinode="1" if vllm_multinode else "",
        vllm_tp=_extract_vllm_tp(lmms_eval_model_args, lm_eval_model_args),
        vllm_nothink_chat_template=(
            ""
            if os.environ.get("VLLM_CHAT_TEMPLATE")
            or "enable_thinking=true" in os.environ.get("LMMS_MODEL_ARGS", "").lower()
            else str(
                Path(
                    files("elliot_eval.resources") / "vllm_nothink_qwen3.jinja"
                ).resolve()
            )
        ),
    )

    # Drop optional #SBATCH directives whose env var is unset, so safe_substitute
    # doesn't leave a literal $ACCOUNT/$NODES/$NODELIST that SLURM rejects (e.g.
    # clusters like ufal define no ACCOUNT; --nodes/--nodelist are only present when
    # the cluster (clusters.yaml) or --nodelist / a slurm_template_var override sets
    # them).
    if not os.environ.get("ACCOUNT"):
        sbatch_script = sbatch_script.replace("#SBATCH --account=$ACCOUNT\n", "")
    if not os.environ.get("QOS"):
        sbatch_script = sbatch_script.replace("#SBATCH --qos=$QOS\n", "")
    if not os.environ.get("CPUS_PER_TASK"):
        sbatch_script = sbatch_script.replace(
            "#SBATCH --cpus-per-task=$CPUS_PER_TASK\n", ""
        )
    if slurm_mem.lower() == "none":
        sbatch_script = sbatch_script.replace(f"#SBATCH --mem={slurm_mem}\n", "")
    if not os.environ.get("NODES"):
        sbatch_script = sbatch_script.replace("#SBATCH --nodes=$NODES\n", "")
        sbatch_script = sbatch_script.replace("#SBATCH --ntasks-per-node=1\n", "")
    if not os.environ.get("NODELIST"):
        sbatch_script = sbatch_script.replace("#SBATCH --nodelist=$NODELIST\n", "")

    # Fill in only cluster settings from the environment; the job's own
    # variables (VENV_PATH, LIMIT, …) and SLURM_* values expand on the node.
    render_names = _cluster_setting_names() | {"NODELIST"} | template_var_names
    _template_env = {
        k: v
        for k, v in os.environ.items()
        if k in render_names and not k.startswith("SLURM_")
    }
    sbatch_script = Template(sbatch_script).safe_substitute(_template_env)

    sbatch_script_path = evals_dir / "submit_evals.sbatch"

    with open(sbatch_script_path, "w") as f:
        f.write(sbatch_script)

    if dry_run:
        logging.info(f"Dry run mode: script generated at {sbatch_script_path}")
        logging.info(
            f"Would run {actual_array_size} array job(s) covering {len(df)} evaluations"
        )
        logging.info(
            f"Each job handles ~{(len(df) + actual_array_size - 1) // actual_array_size} evaluations"
        )
        if local:
            logging.info(
                f"To run locally: SLURM_ARRAY_TASK_ID=0 SLURM_ARRAY_JOB_ID=0 "
                f"SLURM_JOB_ID=0 bash {shlex.quote(str(sbatch_script_path))}"
            )
        else:
            logging.info(
                "To submit the job, run: sbatch " + shlex.quote(str(sbatch_script_path))
            )
        return

    logging.info(f"Evaluation directory: {evals_dir}")
    logging.info(f"Script: {sbatch_script_path}")
    logging.info(f"Job configuration: {csv_path}")
    logging.info(f"Results will be stored in: {evals_dir / 'results'}")

    if local:
        logging.info("Running evaluations locally with bash...")
        local_env = {
            **os.environ,
            "SLURM_ARRAY_TASK_ID": "0",
            "SLURM_ARRAY_JOB_ID": "0",
            "SLURM_JOB_ID": "0",
        }
        try:
            subprocess.run(["bash", str(sbatch_script_path)], env=local_env, check=True)
            logging.info("Local evaluation completed.")
        except subprocess.CalledProcessError as e:
            logging.error(f"Evaluation failed with exit code {e.returncode}")
            raise SystemExit(e.returncode or 1) from e
        return

    try:
        logging.info("Calling sbatch to launch the evaluations")
        logging.info(f"SLURM logs: {slurm_logs_dir}")

        result = subprocess.run(
            ["sbatch"],
            input=sbatch_script,
            text=True,
            check=True,
            capture_output=True,
            env=os.environ,
        )
        logging.info("Job submitted successfully.")
        logging.info(result.stdout)
        job_id_match = re.search(r"Submitted batch job (\d+)", result.stdout)
        if job_id_match:
            job_id = job_id_match.group(1)
            logging.info(f"Monitor job status: squeue -j {job_id}")
            logging.info(f"View job details: scontrol show job {job_id}")
            logging.info(f"Cancel job if needed: scancel {job_id}")
    except subprocess.CalledProcessError as e:
        logging.error(f"Failed to submit job: {e}")
        logging.error(f"sbatch stderr: {e.stderr}")
        raise SystemExit(1) from e
    except FileNotFoundError as e:
        logging.error(
            "sbatch command not found. Please make sure you are on a system with SLURM installed."
        )
        raise SystemExit(1) from e
