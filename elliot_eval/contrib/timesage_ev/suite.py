"""TimeSage-EV contrib suite: one agent episode per scenario, run with the
reference's own runner and agent, scored by its four-axis evaluator.

The model under test and the judge are reached over the OpenAI API. Models
that run on the node are served with vLLM for the length of the run.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import signal
import tarfile
import threading
from collections.abc import Mapping
from pathlib import Path

from elliot_eval.contrib.timesage_ev.task import (
    DATASET_REVISION,
    JUDGE_BACKENDS,
    PRIMARY_METRIC,
    SCENARIOS,
    TASKS,
    TIER,
    build_task_groups,
    judge_backend,
)
from elliot_eval.contrib.timesage_ev.task import (
    SUITE_NAME as SUITE_NAME,
)

logger = logging.getLogger(__name__)

# Variables the scheduler checks as existing paths.
CLUSTER_ENV_VARS = ["TIMESAGE_EV_DIR"]

AXES = (
    "keypoint_accuracy",
    "keypoint_coverage",
    "report_faithfulness",
    "report_quality",
)

AGENT = "smolagents_agent"
# The agent's output budget per model call when agent_args sets none (upstream default).
AGENT_MAX_TOKENS = 8192

_NO_JUDGE = (
    "TIMESAGE_EV_JUDGE_MODEL must name the judge model. The reference's default judge is "
    "Anthropic's (TIMESAGE_EV_JUDGE_BACKEND=anthropic, "
    "TIMESAGE_EV_JUDGE_MODEL=claude-haiku-4-5-20251001); a model served on the "
    "node or behind an OpenAI-compatible API works too."
)


def __getattr__(name: str):
    # Built on access, not at import: a judge served on the node is
    # pre-downloaded like any auxiliary model, and its repo comes from
    # TIMESAGE_EV_JUDGE_MODEL as set when the scheduler reads the groups.
    if name == "TASK_GROUPS":
        return build_task_groups()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _check_judge(env: Mapping[str, str]) -> None:
    if not (env.get("TIMESAGE_EV_JUDGE_MODEL") or "").strip():
        raise ValueError(_NO_JUDGE)
    backend = judge_backend(env)
    if backend not in JUDGE_BACKENDS:
        raise ValueError(
            f"TIMESAGE_EV_JUDGE_BACKEND={backend!r} is not one of {', '.join(JUDGE_BACKENDS)}."
        )


def detect_model_flags(model_path: str) -> str | None:
    """No model flags. Called when a run is scheduled, so a missing judge or an
    unusable clone is refused here, before the job waits in the queue."""
    from elliot_eval.contrib.timesage_ev.upstream import check_clone

    _check_judge(os.environ)
    check_clone(os.environ)
    return None


def memory_threshold(
    context: int | None, max_tokens: int = AGENT_MAX_TOKENS
) -> int | None:
    """Input tokens after which the agent compacts its memory between periods.

    Half of what the context leaves after one reply, so the next period still
    fits; None (the agent's own 200,000) when the context length is unknown.
    """
    if not context:
        return None
    return max(4096, (context - max_tokens) // 2)


def _positive_int(env: Mapping[str, str], name: str) -> int | None:
    raw = (env.get(name) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}.") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}.")
    return value


def _raise_on_sigterm(signum, frame):
    raise SystemExit(128 + signum)


def _stop_on_sigterm() -> tuple[bool, object]:
    """Turn SIGTERM into SystemExit, so `finally` blocks run.

    Returns whether the handler was installed (only the main thread can) and
    the handler it replaced.
    """
    if threading.current_thread() is not threading.main_thread():
        return False, None
    return True, signal.signal(signal.SIGTERM, _raise_on_sigterm)


def _work_dir(output_path: Path) -> Path:
    """A fresh folder for the run's files, next to (not inside) the results folder.

    `collect` reads every JSON file under results/, and the reference writes
    many that are not results.
    """
    parent = output_path.parent
    base = parent.parent if parent.name == "results" else parent
    work = base / "timesage_ev" / output_path.stem
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    return work


def _bypass_proxy_for_localhost(env: dict[str, str]) -> None:
    for name in ("NO_PROXY", "no_proxy"):
        hosts = [h for h in (env.get(name) or "").split(",") if h.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in hosts:
                hosts.append(host)
        env[name] = ",".join(hosts)


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _pack(work: Path, archive: Path) -> None:
    """The reference's run files and the server logs, without the judge cache."""
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(work.iterdir()):
            if path.name != "judge_cache":
                tar.add(path, arcname=path.name)


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Play one scenario's episode with the reference runner and write the result JSON."""
    from elliot_eval.contrib.timesage_ev import data, serving, upstream

    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of {sorted(TASKS)}.")
    scenario_id = TASKS[task]
    try:
        _check_judge(env)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None
    judge_model = env["TIMESAGE_EV_JUDGE_MODEL"].strip()
    backend = judge_backend(env)
    judge_base_url = (env.get("TIMESAGE_EV_JUDGE_BASE_URL") or "").strip()
    judge_api_key = (env.get("TIMESAGE_EV_JUDGE_API_KEY") or "").strip()
    extra_args = shlex.split(env.get("TIMESAGE_EV_ARGS") or "")
    vllm_args = shlex.split(env.get("TIMESAGE_EV_VLLM_ARGS") or "")
    judge_vllm_args = shlex.split(env.get("TIMESAGE_EV_JUDGE_VLLM_ARGS") or "")
    start_timeout = _positive_int(env, "TIMESAGE_EV_SERVER_TIMEOUT") or (
        serving.DEFAULT_START_TIMEOUT
    )
    limit = _positive_int(env, "LIMIT")

    up = upstream.locate(env)
    scen_dir = data.scenario_dir(scenario_id)
    all_periods = data.periods(scen_dir)
    periods = all_periods[:limit] if limit else all_periods
    partial = len(periods) < len(all_periods)
    if partial:
        logger.warning(
            "Partial TimeSage-EV run (%d/%d periods, limit=%s); marking result as limited.",
            len(periods),
            len(all_periods),
            limit,
        )

    output_path = Path(output_path)
    work = _work_dir(output_path)
    exp_root = work / "exp"

    api_base = (env.get("OPENAI_BASE_URL") or "").strip()
    api_key = (env.get("OPENAI_API_KEY") or "").strip()
    use_api = bool(api_base or api_key)
    judge_is_model = (
        backend == "self_hosted" and not judge_base_url and judge_model == model_path
    )
    judge_on_node = backend == "self_hosted" and not judge_base_url and not judge_is_model

    runner_env = dict(env)
    runner_env.pop("TIMESAGE_RESUME", None)
    runner_env["TIMESAGE_EVAL_CACHE"] = str(work / "judge_cache")
    _bypass_proxy_for_localhost(runner_env)

    servers: list = []
    # A SIGTERM (ROW_TIMEOUT, scancel) must still stop the servers below.
    handler_installed, previous_handler = _stop_on_sigterm()
    try:
        model_gpus, judge_gpus, shared = serving.split_gpus(
            serving.visible_gpus(env), with_judge=judge_on_node and not use_api
        )
        if judge_on_node and use_api:
            # Only the judge runs on the node: it gets every GPU.
            judge_gpus, shared = serving.visible_gpus(env), False

        # The model under test.
        model_key = None
        if use_api:
            model_backend = "api"
            if api_base:
                lm_provider, lm_base_url, model_key = (
                    "self_hosted",
                    api_base,
                    api_key or None,
                )
                context = serving.context_length(api_base, model_path, api_key or None)
            else:  # OPENAI_API_KEY alone: OpenAI's own API
                lm_provider, lm_base_url, context = "openai", None, None
        else:
            model_backend = "vllm"
            server = serving.start_vllm(
                "model",
                model_path,
                gpus=model_gpus,
                shared=shared,
                extra_args=vllm_args,
                log_path=work / "vllm_model.log",
                env=env,
                start_timeout=start_timeout,
            )
            servers.append(server)
            lm_provider, lm_base_url, context = (
                "self_hosted",
                server.base_url,
                server.max_model_len,
            )

        # The judge.
        judge_url, judge_key = None, None
        if backend == "self_hosted":
            if judge_base_url:
                judge_url, judge_key, judge_server = (
                    judge_base_url,
                    judge_api_key or None,
                    "api",
                )
            elif judge_is_model:
                if lm_base_url is None:
                    raise RuntimeError(
                        "The judge is the model under test, which runs on OpenAI's API: "
                        "set TIMESAGE_EV_JUDGE_BACKEND or TIMESAGE_EV_JUDGE_BASE_URL."
                    )
                judge_url, judge_key, judge_server = (
                    lm_base_url,
                    model_key,
                    "model server",
                )
            else:
                jserver = serving.start_vllm(
                    "judge",
                    judge_model,
                    gpus=judge_gpus,
                    shared=shared,
                    extra_args=judge_vllm_args,
                    log_path=work / "vllm_judge.log",
                    env=env,
                    start_timeout=start_timeout,
                )
                servers.append(jserver)
                judge_url, judge_server = jserver.base_url, "vllm"
        else:
            judge_server = "api"

        # The reference reads one key, SELF_HOSTED_API_KEY, for every
        # self-hosted endpoint, the agent's and the judge's alike.
        keys = {k for k in (model_key, judge_key) if k}
        if len(keys) > 1:
            raise RuntimeError(
                "The model's and the judge's endpoints need different API keys, but the "
                "TimeSage-EV runner sends one key (SELF_HOSTED_API_KEY) to both."
            )
        if keys:
            runner_env["SELF_HOSTED_API_KEY"] = keys.pop()

        args = [
            "--agent",
            AGENT,
            "--agent-arg",
            f"lm_provider={lm_provider}",
            "--agent-arg",
            f"lm_model={model_path}",
        ]
        if lm_base_url:
            args += ["--agent-arg", f"lm_base_url={lm_base_url}"]
        args += ["--agent-arg", "memory_policy=hybrid"]
        threshold = memory_threshold(context)
        if threshold:
            args += ["--agent-arg", f"memory_compact_token_threshold={threshold}"]
        args += ["--judge", backend, "--judge-model", judge_model]
        if judge_url:
            args += ["--judge-base-url", judge_url]
        if partial:
            args += ["--periods", ",".join(periods)]
        args += extra_args

        upstream.run_episode(up, exp_root, scen_dir, args, env=runner_env, cwd=work)
        for server in servers:
            if not server.alive():
                raise RuntimeError(
                    f"The {server.name} server stopped during the episode; not writing "
                    f"a score. Last lines of {server.log_path}:\n{server.log_tail()}"
                )
        episode = upstream.read_episode(exp_root, scenario_id)
    except BaseException:
        logger.error("TimeSage-EV %s failed; its files are kept in %s", task, work)
        raise
    finally:
        for server in servers:
            server.stop()
        if handler_installed:
            signal.signal(
                signal.SIGTERM,
                signal.SIG_DFL if previous_handler is None else previous_handler,
            )

    scores = episode.scores
    n_scored = int(scores.get("n_scored") or 0)
    if n_scored == 0 or _number(scores.get("mean_aggregate")) is None:
        hint = (
            " The agent answered, but the judge scored no period: check that the "
            "judge is reachable and answers."
            if int(scores.get("n_ok") or 0)
            else ""
        )
        raise RuntimeError(
            f"No period of {scenario_id} was scored (episode status "
            f"{episode.meta.get('status')}, {scores.get('n_completed')} of "
            f"{scores.get('n_periods')} periods played); not writing a score.{hint} "
            f"The run's files are in {work}."
        )
    metrics: dict[str, float | int] = {PRIMARY_METRIC: float(scores["mean_aggregate"])}
    if _number(scores.get("pass_rate")) is not None:
        metrics["pass_rate"] = float(scores["pass_rate"])
    axis_means = scores.get("axis_means") or {}
    for axis in AXES:
        value = _number(axis_means.get(axis))
        if value is not None:
            metrics[axis] = value
    for key in ("n_periods", "n_completed", "n_ok", "n_scored", "pass_count"):
        metrics[key] = int(scores.get(key) or 0)
    # The score covers the periods played. Fewer than the scenario has (a
    # --limit run, or an episode that stopped early after a crash or a
    # timeout) is marked like a --limit run, so `collect --check` does not
    # count it as a full evaluation.
    played = metrics["n_completed"]
    limited = played < len(all_periods)
    if played < metrics["n_periods"]:
        logger.warning(
            "TimeSage-EV %s: the episode stopped after %d of %d periods (status %s); "
            "the result covers those periods and is marked as limited.",
            scenario_id,
            played,
            metrics["n_periods"],
            episode.meta.get("status"),
        )
    elif episode.meta.get("status") != "ok":
        logger.warning(
            "TimeSage-EV %s: episode status %s, %d of %d periods ok, %d scored.",
            scenario_id,
            episode.meta.get("status"),
            metrics["n_ok"],
            metrics["n_periods"],
            n_scored,
        )

    run_config = episode.config
    agent_args = {
        k: v
        for k, v in (run_config.get("agent_args") or {}).items()
        if "key" not in k.lower()
    }
    task_config: dict = {
        "num_fewshot": n_shot,
        "output_type": "generate_until",
        "generation_kwargs": {
            "temperature": float(agent_args.get("temperature") or 0.0),
            "max_tokens": int(agent_args.get("max_tokens") or AGENT_MAX_TOKENS),
        },
        "scenario": scenario_id,
        "domain": SCENARIOS[scenario_id],
        "tier": TIER,
        "reference_commit": up.commit,
        "dataset_revision": DATASET_REVISION,
        "mode": "episode",
        "agent": AGENT,
        "agent_args": agent_args,
        "judge": run_config.get("judge"),
        "judge_server": judge_server,
        "model_backend": model_backend,
        "context_length": context,
        "episode_status": episode.meta.get("status"),
        "partial": limited,
        "n_total_periods": len(all_periods),
    }
    for key in ("strategy", "seed", "timeout", "feedback_mode", "isolation"):
        if key in run_config:
            task_config[key] = run_config[key]
    if vllm_args:
        task_config["vllm_args"] = vllm_args
    if judge_vllm_args:
        task_config["judge_vllm_args"] = judge_vllm_args
    if extra_args:
        task_config["extra_args"] = extra_args

    payload: dict = {
        "model_name_or_path": model_path,
        "results": {task: metrics},
        "configs": {task: task_config},
    }
    if limited:
        payload["config"] = {"limit": played}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if (env.get("LOG_SAMPLES") or "").strip():
        samples_path = output_path.with_name(f"{output_path.stem}_samples.jsonl")
        with open(samples_path, "w", encoding="utf-8") as f:
            for rec in upstream.period_records(episode):
                f.write(json.dumps({"task": task, **rec}, ensure_ascii=False) + "\n")
        archive = output_path.with_name(f"{output_path.stem}_timesage_ev.tar.gz")
        _pack(work, archive)
        logger.info("Per-period records in %s, the full run in %s", samples_path, archive)
    shutil.rmtree(work, ignore_errors=True)

    logger.info(
        "TimeSage-EV %s: %s=%.2f over %d scored periods (%d of %d ok)",
        scenario_id,
        PRIMARY_METRIC,
        metrics[PRIMARY_METRIC],
        n_scored,
        metrics["n_ok"],
        metrics["n_periods"],
    )


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if (
            task_name in TASKS
            and isinstance(task_results, dict)
            and PRIMARY_METRIC in task_results
        ):
            model_id = data.get("model_name_or_path", "unknown")
            configs = data.get("configs", {})
            n_shot = (
                configs.get(task_name, {}) if isinstance(configs, dict) else {}
            ).get("num_fewshot", 0)
            metrics = {
                k: v
                for k, v in task_results.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            return model_id, task_name, int(n_shot), metrics
    return None
