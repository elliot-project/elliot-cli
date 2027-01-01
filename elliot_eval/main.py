import logging
import os
from pathlib import Path

import typer
from typer import rich_utils

from elliot_eval.config import EvalConfig
from elliot_eval.env import cli_name
from elliot_eval.push import push_results
from elliot_eval.results import collect_results, settings_text
from elliot_eval.utils import _filter_warnings, _setup_logging, version_info

# Override Typer's default cyan colour scheme with colours that are readable
# on both light (white) and dark terminal backgrounds.
rich_utils.COLOR_OPTIONS_PANEL_TITLE = "bold blue"
rich_utils.COLOR_ARGUMENTS_PANEL_TITLE = "bold blue"
rich_utils.COLOR_COMMANDS_PANEL_TITLE = "bold blue"
rich_utils.STYLE_OPTION = "bold blue"
rich_utils.STYLE_SWITCH = "bold dark_green"
rich_utils.STYLE_NEGATIVE_OPTION = "bold magenta"
rich_utils.STYLE_NEGATIVE_SWITCH = "bold magenta"
rich_utils.STYLE_METAVAR = "dark_orange3"
rich_utils.STYLE_OPTION_DEFAULT = "dim"

app = typer.Typer(
    name="elliot-eval",
    help="ELLIOT Eval: evaluate language and multimodal models on local GPUs and "
    "SLURM clusters",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"elliot-eval {version_info()}")
        raise typer.Exit()


@app.callback()
def _app_options(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_print_version,
        is_eager=True,
        help="Print the version, the commit it was installed from and the harness "
        "versions, then exit. Include it in bug reports.",
    ),
) -> None:
    pass


def schedule_evals(
    models: str | None = None,
    tasks: str | None = None,
    task_groups: str | None = None,
    n_shot: list[int] | None = None,
    eval_csv_path: str | None = None,
    *,
    config: str | None = None,
    max_array_len: int | None = None,
    tasks_per_job: int | None = None,
    limit: int | None = None,
    log_samples: bool | None = None,
    verbose: bool | None = None,
    download_only: bool | None = None,
    dry_run: bool | None = None,
    skip_checks: bool | None = None,
    trust_remote_code: bool | None = None,
    venv_path: str | None = None,
    lm_eval_include_path: str | None = None,
    lighteval_custom_tasks: str | None = None,
    local: bool | None = None,
    load_in_4bit: bool | None = None,
    load_in_8bit: bool | None = None,
    slurm_template_var: str | None = None,
    judgearena_kwargs: str | None = None,
    chat_template_args: str | None = None,
    gen_kwargs: str | None = None,
    allow_missing_judge: bool | None = None,
    nodelist: str | None = None,
) -> None:
    """Schedule evaluation jobs for a given set of models, tasks, and number of shots.

    Args:
        models: A string of comma-separated model paths or Hugging Face model identifiers.
            Warning: model args such as `EleutherAI/pythia-160m,revision=step100000` are
            not supported — commas separate models here, and the SLURM-side CSV reader
            also splits rows on commas, so `eval_csv_path` cannot carry them either.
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
            A group (or super_group) may be scoped to one or more languages with a bracket, e.g.
            `--task-groups "oellm-multilingual[deu_Latn]"` or
            `--task-groups "sib200-eu[fra_Latn|deu_Latn],flores-200-eu-to-eng[deu_Latn]"`. Bracketed
            codes are separated by `,` or `|`; unknown codes raise, and a bracket that matches no
            task in its group raises.
        n_shot: An integer or list of integers specifying the number of shots applied to `tasks`.
        eval_csv_path: A path to a CSV file containing evaluation data.
            Warning: exclusive argument. Cannot specify `models`, `tasks`, `task_groups`, or `n_shot` when `eval_csv_path` is provided.
        config: Path to a YAML config file. CLI flags override YAML values
            (explicitly passing a flag wins even when it equals the default,
            e.g. `--no-dry-run` overrides a YAML `dry_run: true`).
        max_array_len: The maximum number of jobs to schedule to run concurrently. Default 128.
            Warning: this is not the number of jobs in the array job. This is determined by the environment variable `QUEUE_LIMIT`.
        tasks_per_job: The maximum number of lm-eval-harness tasks evaluated by a single
            `lm_eval` call. Tasks that share a model and shot count are evaluated together,
            so the model is loaded once instead of once per task. `lm_eval` fails the whole
            call if one task raises, so this caps how many tasks a single failure takes
            down; 1 restores one call per task. Default 8.
        limit: If set, limit the number of samples per task (useful for quick testing).
            Passes --limit to lm_eval, --max_samples to lighteval, and
            --generation.n_instructions to JudgeArena. evalchemy's own benchmarks
            ignore the value: they get --debug, which runs a fixed subset (the first
            2 questions, 10 for LiveCodeBench).
        log_samples: If True, save every sample (prompt, model output, and
            per-sample metrics) instead of only the aggregated scores. Passes
            --log_samples to lm-eval-harness and --save-details to lighteval,
            but nothing to evalchemy, whose benchmarks crash on it, or to
            lmms-eval. Off by default. lm-eval-harness always gets --write_out,
            which logs each task's first sample either way.
        download_only: If True, only download the datasets and models and exit.
        dry_run: If True, generate the SLURM script but don't submit it to the scheduler.
        skip_checks: If True, skip container image, environment pre-flight (engine availability
            in the venv/container per scheduled suite), model validation, and dataset
            pre-download checks for faster execution.
        trust_remote_code: If True, trust remote code when downloading datasets AND
            at eval time for lm_eval / lighteval / evalchemy (previously hardcoded
            True at eval time). lmms-eval adapters manage their own loading.
            Default True. Workflow might fail if set to False.
        venv_path: Path to a Python virtual environment. If provided, evaluations run directly using
            this venv instead of inside a Singularity/Apptainer container.
        lm_eval_include_path: Path to a directory containing custom lm_eval task YAML definitions.
            Passed as --include_path to lm_eval. Defaults to the bundled custom_lm_eval_tasks
            directory shipped with the package, which overrides broken upstream tasks
            (e.g. mgsm_native_cot_fr/de/es). Override to point at additional task YAMLs.
        lighteval_custom_tasks: Path to a Python file of custom lighteval task definitions.
            Passed as --custom-tasks to lighteval. Defaults to the bundled
            custom_lighteval_tasks/reasoning/reasoning.py (multilingual GPQA Diamond).
        local: If True, run evaluations directly on the local machine using bash instead of
            submitting to SLURM. Requires --venv-path. Skips cluster environment detection and
            runs all evaluations sequentially in a single process.
        load_in_4bit: Load models 4-bit quantized (bitsandbytes) — applies to the
            lm_eval / lmms_eval / evalchemy engines via --model_args; lighteval rows
            are unaffected and contrib suites only opt in via the ELLIOT_QUANTIZATION
            env var (a warning lists any full-precision rows). Recorded in the run's
            provenance.json. NVIDIA-first; ROCm (LUMI) support depends on
            bitsandbytes' ROCm build. Mutually exclusive with load_in_8bit.
        load_in_8bit: Same as load_in_4bit but 8-bit quantization.
        slurm_template_var: JSON object of template variable overrides. Use exact env var names
            (PARTITION, ACCOUNT, GPUS_PER_NODE, SLURM_MEM, NODES). "TIME" overrides the time limit.
            Example: '{"PARTITION":"dev-g","ACCOUNT":"FOO","TIME":"02:00:00","GPUS_PER_NODE":2,"SLURM_MEM":"96G","NODES":"1"}'
        judgearena_kwargs: Extra JudgeArena CLI arguments as a JSON object, with names
            such as `judge.model`, e.g. '{"judge.model":"VLLM/Qwen/Qwen3-4B"}'.
            elliot-eval sets the task, candidate model, result folder and sample limit.
        chat_template_args: Settings passed to the model's chat template, under the
            model's own names, as key=value pairs or a JSON object, e.g.
            "enable_thinking=false" (Qwen3) or "reasoning_effort=high" (gpt-oss).
            Turns the chat template on and cuts the reasoning text off before
            scoring. lm-eval tasks only; the other suites refuse it.
        gen_kwargs: Generation settings passed to lm-eval and lmms-eval as
            --gen_kwargs, e.g. "max_gen_toks=4096,temperature=0.6" (lmms-eval
            reads key=value pairs only). Thinking needs a much larger
            max_gen_toks than most task defaults.
        allow_missing_judge: If True, allow scheduling tasks that need an LLM judge
            (e.g. activitynetqa, AudioBench chat-style tasks) when ``OPENAI_API_KEY``
            is not set. Those tasks will emit null performance values. Default False —
            strict pre-flight refuses to schedule without the key.
        nodelist: Optional SLURM nodelist to constrain the job to specific node(s),
            e.g. "tdll-3gpu4". Passed through as #SBATCH --nodelist. If unset, no
            node constraint is added.
    """
    from elliot_eval.scheduler import schedule_evals as _sched

    cli_cfg = EvalConfig.from_cli_kwargs(
        models=models,
        tasks=tasks,
        task_groups=task_groups,
        n_shot=n_shot,
        eval_csv_path=eval_csv_path,
        max_array_len=max_array_len,
        tasks_per_job=tasks_per_job,
        limit=limit,
        log_samples=log_samples,
        verbose=verbose,
        download_only=download_only,
        dry_run=dry_run,
        skip_checks=skip_checks,
        trust_remote_code=trust_remote_code,
        venv_path=venv_path,
        lm_eval_include_path=lm_eval_include_path,
        lighteval_custom_tasks=lighteval_custom_tasks,
        local=local,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        slurm_template_var=slurm_template_var,
        judgearena_kwargs=judgearena_kwargs,
        chat_template_args=chat_template_args,
        gen_kwargs=gen_kwargs,
        allow_missing_judge=allow_missing_judge,
        nodelist=nodelist,
    )

    if config:
        yaml_cfg = EvalConfig.from_yaml(config)
        cfg = yaml_cfg.merge(cli_cfg)
        logging.info(f"Loaded config from {config} (CLI flags override)")
    else:
        cfg = cli_cfg

    cfg.validate()
    _setup_logging(cfg.verbose)

    models_str: str | None = None
    if cfg._model_paths():
        models_str = ",".join(cfg._model_paths())

    _sched(
        models=models_str,
        tasks=",".join(cfg.tasks) if cfg.tasks else None,
        task_groups=",".join(cfg.task_groups) if cfg.task_groups else None,
        n_shot=cfg.n_shot,
        eval_csv_path=cfg.eval_csv_path,
        max_array_len=cfg.slurm.max_array_len,
        tasks_per_job=cfg.tasks_per_job,
        limit=cfg.limit,
        log_samples=cfg.log_samples,
        verbose=cfg.verbose,
        download_only=cfg.download_only,
        dry_run=cfg.dry_run,
        skip_checks=cfg.skip_checks,
        trust_remote_code=cfg.trust_remote_code,
        venv_path=cfg.venv_path,
        lm_eval_include_path=cfg.lm_eval_include_path,
        lighteval_custom_tasks=cfg.lighteval_custom_tasks,
        local=cfg.local,
        slurm_template_var=cfg.slurm_template_var_json,
        judgearena_kwargs=cfg.judgearena_kwargs,
        allow_missing_judge=cfg.allow_missing_judge,
        nodelist=cfg.nodelist,
        chat_template_args=cfg.chat_template_args,
        gen_kwargs=cfg.gen_kwargs,
        load_in_4bit=cfg.load_in_4bit,
        load_in_8bit=cfg.load_in_8bit,
    )


def list_tasks(*, group: str | None = None) -> None:
    """List available task groups and their tasks.

    Args:
        group: If provided, show tasks within this specific group.
    """
    from rich.table import Table

    from elliot_eval.task_groups import (
        TaskGroup,
        _parse_task_groups,
        get_all_task_group_names,
    )
    from elliot_eval.utils import get_console

    console = get_console()
    all_names = get_all_task_group_names()

    if group:
        all_names = [group]

    parsed = _parse_task_groups(all_names)

    table = Table(title="Available Task Groups")
    table.add_column("Group", style="bold")
    table.add_column("Suite")
    table.add_column("Tasks", justify="right")
    table.add_column("N-shots")
    table.add_column("Description")

    for name in sorted(parsed.keys()):
        g = parsed[name]
        if isinstance(g, TaskGroup):
            n_shots_set = set()
            for t in g.tasks:
                for s in t.n_shots or []:
                    n_shots_set.add(s)
            n_shots_str = ", ".join(str(s) for s in sorted(n_shots_set))
            table.add_row(
                name,
                g.suite,
                str(len(g.tasks)),
                n_shots_str,
                g.description,
            )
        else:
            # SuperGroup
            total_tasks = sum(len(sg.tasks) for sg in g.task_groups)
            table.add_row(
                name,
                "mixed",
                str(total_tasks),
                "",
                g.description,
            )

    console.print(table)


def compare(
    result_a: str,
    result_b: str,
    *,
    verbose: bool = False,
) -> None:
    """Compare two evaluation result files or directories.

    Args:
        result_a: Path to first results JSON file or directory containing results.json
        result_b: Path to second results JSON file or directory containing results.json
        verbose: Enable verbose logging
    """
    import json

    from rich.table import Table

    from elliot_eval.utils import get_console

    _setup_logging(verbose)

    def _load_results(path_str: str) -> list[dict]:
        p = Path(path_str)
        if p.is_dir():
            # collect_results writes eval_results.json; accept the legacy
            # results.json name as a fallback.
            candidate = p / "eval_results.json"
            p = candidate if candidate.exists() else p / "results.json"
        if not p.exists():
            raise FileNotFoundError(f"Results file not found: {p}")
        data = json.loads(p.read_text())
        return data.get("results", [])

    results_a = _load_results(result_a)
    results_b = _load_results(result_b)

    # Pair rows by (model, task, n_shot, metric) — model identity matters:
    # collected files routinely contain several models, and a model-less
    # key would silently overwrite rows across models. Rows can also carry
    # their run settings (envelope 1.4): rows with different settings are
    # not compared, and a row without recorded settings matches any. Scores
    # from a quantized model or a --limit run are marked in the table.
    def _index(results: list[dict]) -> dict[tuple, list[dict]]:
        idx: dict[tuple, list[dict]] = {}
        for r in results:
            key = (
                r.get("model", ""),
                r.get("task", ""),
                r.get("n_shot", 0),
                r.get("metric", ""),
            )
            idx.setdefault(key, []).append(r)
        return idx

    def _settings(r: dict) -> tuple:
        return tuple(
            None if r.get(k) is None else json.dumps(r[k], sort_keys=True)
            for k in ("generation", "chat_template_args")
        )

    def _alike(a: dict, b: dict, keys: tuple[str, ...]) -> bool:
        return _settings(a) == _settings(b) and all(a.get(k) == b.get(k) for k in keys)

    def _pair(left: list[dict], right: list[dict]) -> list[tuple]:
        left, right = list(left), list(right)
        pairs = []
        # Like with like first, then rows that differ in --limit, and last
        # rows that differ in quantization.
        for keys in (("quantization", "limit"), ("quantization",), ()):
            for ra in list(left):
                rb = next((r for r in right if _alike(ra, r, keys)), None)
                if rb is not None:
                    pairs.append((ra, rb))
                    left.remove(ra)
                    right.remove(rb)
        if len(left) == 1 and len(right) == 1:
            (gen_a, chat_a), (gen_b, chat_b) = _settings(left[0]), _settings(right[0])
            # Sampling settings an older file didn't record match any; missing
            # chat template settings mean the run had no chat template.
            if (gen_a is None or gen_b is None or gen_a == gen_b) and chat_a == chat_b:
                pairs.append((left[0], right[0]))
                left, right = [], []
        return pairs + [(ra, None) for ra in left] + [(None, rb) for rb in right]

    def _score(r: dict | None) -> str:
        """The score, with a note when it isn't a full, full-precision run."""
        if r is None or r.get("performance") is None:
            return "—"
        notes = [r["quantization"]] if r.get("quantization") else []
        if r.get("limit") is not None:
            notes.append(f"limit {r['limit']}")
        return f"{r['performance']:.4f}" + (f" ({', '.join(notes)})" if notes else "")

    idx_a = _index(results_a)
    idx_b = _index(results_b)
    # n_shot legitimately mixes ints and strings ("unknown") — sort on a
    # stringified key to avoid TypeError.
    all_keys = sorted(
        set(idx_a.keys()) | set(idx_b.keys()),
        key=lambda k: tuple(str(x) for x in k),
    )
    with_settings = any(
        r.get("generation") is not None or r.get("chat_template_args") is not None
        for r in (*results_a, *results_b)
    )

    console = get_console()
    table = Table(title="Comparison")
    table.add_column("Model", style="bold")
    table.add_column("Task", style="bold")
    table.add_column("N-shot", justify="right")
    table.add_column("Metric")
    if with_settings:
        table.add_column("Sampling settings")
    table.add_column("A", justify="right")
    table.add_column("B", justify="right")
    table.add_column("Δ", justify="right")  # Delta

    for model, task, n_shot, metric in all_keys:
        rows = []
        for ra, rb in _pair(
            idx_a.get((model, task, n_shot, metric), []),
            idx_b.get((model, task, n_shot, metric), []),
        ):
            # Show the settings of the side that recorded them.
            src = ra if ra is not None and ra.get("generation") is not None else None
            src = src or rb or ra
            settings = settings_text(src.get("generation"), src.get("chat_template_args"))
            rows.append((settings, ra, rb))
        for settings, ra, rb in sorted(rows, key=lambda row: row[0]):
            val_a = ra.get("performance") if ra is not None else None
            val_b = rb.get("performance") if rb is not None else None
            if val_a is not None and val_b is not None:
                delta = val_b - val_a
                str_delta = f"{delta:+.4f}"
            else:
                str_delta = "—"
            cells = [model, task, str(n_shot), metric]
            if with_settings:
                cells.append(settings)
            table.add_row(*cells, _score(ra), _score(rb), str_delta)

    console.print(table)


def doctor(
    *,
    venv_path: str | None = None,
    task_groups: str | None = None,
) -> None:
    """Diagnose the evaluation environment.

    Checks cluster detection, required environment variables, HF cache health,
    SLURM binaries, the container image, and — when --venv-path is given —
    probes the venv for every engine the platform knows about (lm-eval,
    lighteval, lmms-eval, evalchemy, contrib plugins).

    Args:
        venv_path: Venv to probe; same value you would pass to schedule.
        task_groups: Comma-separated task groups you intend to run. Engines
            these groups need are treated as required — if they are missing,
            the command exits non-zero. Without this, missing engines are
            reported as warnings only.
    """
    from rich.table import Table

    from elliot_eval.envcheck import FAIL, OK, WARN, run_doctor_checks
    from elliot_eval.utils import get_console

    groups_list = (
        [g.strip() for g in task_groups.split(",") if g.strip()] if task_groups else None
    )
    results = run_doctor_checks(venv_path=venv_path, task_groups=groups_list)

    console = get_console()
    table = Table(title="elliot-eval doctor")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    icons = {
        OK: "[green]OK[/green]",
        WARN: "[yellow]WARN[/yellow]",
        FAIL: "[red]FAIL[/red]",
    }
    for r in results:
        table.add_row(r.name, icons.get(r.status, r.status), r.detail)
    console.print(table)

    failures = [r for r in results if r.status == FAIL]
    if failures:
        console.print(f"[red]{len(failures)} check(s) failed.[/red]")
        raise typer.Exit(1)
    console.print("[green]No failing checks.[/green]")


def eval_command(
    config: str | None = None,
    *,
    models: str | None = None,
    tasks: str | None = None,
    task_groups: str | None = None,
    n_shot: list[int] | None = None,
    eval_csv_path: str | None = None,
    max_array_len: int | None = None,
    tasks_per_job: int | None = None,
    limit: int | None = None,
    log_samples: bool | None = None,
    verbose: bool | None = None,
    download_only: bool | None = None,
    dry_run: bool | None = None,
    skip_checks: bool | None = None,
    trust_remote_code: bool | None = None,
    venv_path: str | None = None,
    lm_eval_include_path: str | None = None,
    lighteval_custom_tasks: str | None = None,
    local: bool | None = None,
    load_in_4bit: bool | None = None,
    load_in_8bit: bool | None = None,
    slurm_template_var: str | None = None,
    judgearena_kwargs: str | None = None,
    chat_template_args: str | None = None,
    gen_kwargs: str | None = None,
    allow_missing_judge: bool | None = None,
    nodelist: str | None = None,
) -> None:
    """Run evaluations from a YAML config file.

    All CLI flags override values in --config. Delegates to schedule.

    Args:
        config: Path to a YAML config file.
        models: Comma-separated model paths or HF identifiers (overrides config).
        tasks: Comma-separated task names (overrides config).
        task_groups: Comma-separated task group names (overrides config).
        n_shot: Number(s) of shots applied to tasks (overrides config).
        eval_csv_path: Path to a CSV with evaluation jobs (overrides config).
        max_array_len: Maximum concurrent SLURM array jobs.
        tasks_per_job: Maximum lm-eval-harness tasks per `lm_eval` call (default 8).
        limit: Limit samples per task.
        log_samples: Save every sample (lm-eval-harness and lighteval only).
        download_only: Only pre-download models and datasets, then exit.
        dry_run: Generate the SLURM script without submitting.
        skip_checks: Skip container/model/dataset validation.
        trust_remote_code: Trust remote code when downloading datasets.
        venv_path: Python venv path. When set, runs in venv instead of Singularity.
        lm_eval_include_path: Path to custom lm_eval task YAML definitions directory.
        lighteval_custom_tasks: Python file of custom lighteval tasks (default: bundled).
        local: Run evaluations locally instead of submitting to SLURM.
        slurm_template_var: JSON object of SLURM overrides.
        judgearena_kwargs: JSON object of extra JudgeArena CLI arguments.
        chat_template_args: Settings passed to the model's chat template (see schedule).
        gen_kwargs: Generation settings for lm-eval and lmms-eval (see schedule).
        nodelist: Optional SLURM nodelist to constrain the job to specific node(s).
        verbose: Enable verbose logging.
    """
    schedule_evals(
        models=models,
        tasks=tasks,
        task_groups=task_groups,
        n_shot=n_shot,
        eval_csv_path=eval_csv_path,
        config=config,
        max_array_len=max_array_len,
        tasks_per_job=tasks_per_job,
        limit=limit,
        log_samples=log_samples,
        verbose=verbose,
        download_only=download_only,
        dry_run=dry_run,
        skip_checks=skip_checks,
        trust_remote_code=trust_remote_code,
        venv_path=venv_path,
        lm_eval_include_path=lm_eval_include_path,
        lighteval_custom_tasks=lighteval_custom_tasks,
        local=local,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        slurm_template_var=slurm_template_var,
        judgearena_kwargs=judgearena_kwargs,
        allow_missing_judge=allow_missing_judge,
        nodelist=nodelist,
        chat_template_args=chat_template_args,
        gen_kwargs=gen_kwargs,
    )


# Register CLI commands
app.command("schedule")(schedule_evals)
app.command("eval")(eval_command)
app.command("collect")(collect_results)
app.command("push")(push_results)
app.command("list-tasks")(list_tasks)
app.command("compare")(compare)
app.command("doctor")(doctor)


def main() -> None:
    _filter_warnings()
    # Shell completion runs the command on every TAB press; stay silent there.
    completing = "_OELLM_EVAL_COMPLETE" in os.environ
    if cli_name() == "oellm-eval" and not completing:
        typer.echo(
            "oellm-eval is now called elliot-eval; the old command will be removed in "
            "a later release.",
            err=True,
        )
    app()
