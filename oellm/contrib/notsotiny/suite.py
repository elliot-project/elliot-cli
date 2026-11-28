"""NotSoTiny contrib suite (https://arxiv.org/abs/2512.20823)"""

from __future__ import annotations

import logging
from pathlib import Path

from oellm.contrib.notsotiny.task import SUITE_NAME, TASKS

logger = logging.getLogger(__name__)

CLUSTER_ENV_VARS = ["NOTSOTINY_DATA_DIR"]

TASK_GROUPS: dict = {
    "task_metrics": {t.engine_task_name: t.primary_metric for t in TASKS.values()},
    "task_groups": {
        **{
            t.task_group_name: {
                "suite": SUITE_NAME,
                "n_shots": t.n_shots,
                "description": t.description,
                "tasks": [{"task": t.engine_task_name}],
            }
            for t in TASKS.values()
        },
        "notsotiny": {
            "suite": SUITE_NAME,
            "n_shots": [0],
            "description": "Every NotSoTiny release (25-12 and 26-07).",
            "tasks": [{"task": t.engine_task_name} for t in TASKS.values()],
        },
    },
}


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate one release against an OpenAI-compatible endpoint (a vLLM
    server or a hosted API) at OPENAI_BASE_URL. ``max_tokens`` is never sent,
    so the server's default applies (vLLM: ``max_model_len - prompt_tokens``).
    """
    from openai import OpenAI

    from oellm.contrib.notsotiny.data import dataset_revision, load_problems

    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of {sorted(TASKS)}.")

    # Fail on configuration before any request is sent.
    data_dir = env.get("NOTSOTINY_DATA_DIR", "")
    if not data_dir:
        raise RuntimeError(
            "NOTSOTINY_DATA_DIR must point at the cloned NotSoTiny-*-CVDP repos."
        )
    # A vLLM server started without --api-key accepts any key.
    client = OpenAI(
        base_url=env.get("OPENAI_BASE_URL"),
        api_key=env.get("OPENAI_API_KEY") or "EMPTY",
    )
    served = sorted(m.id for m in client.models.list())
    if model_path not in served:
        raise RuntimeError(
            f"Model {model_path!r} is not available at {client.base_url} "
            f"(available: {', '.join(served) or 'none'})."
        )

    limit_raw = env.get("LIMIT", "").strip()
    problems = load_problems(data_dir, task, int(limit_raw) if limit_raw else None)
    logger.info(
        "NotSoTiny %s: %d problems (dataset revision %s), endpoint %s, model %s",
        task,
        len(problems),
        dataset_revision(data_dir, task),
        client.base_url,
        model_path,
    )

    raise NotImplementedError("NotSoTiny generation and scoring are not implemented yet.")


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    """Claim *data* if it is this suite's output, else return None."""
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if task_name not in TASKS or not isinstance(task_results, dict):
            continue
        if "equiv_pass@1" not in task_results:
            continue
        model_id = data.get("model_name_or_path", "unknown")
        n_shot = data.get("configs", {}).get(task_name, {}).get("num_fewshot", 0)
        metrics = {k: v for k, v in task_results.items() if isinstance(v, (int, float))}
        return model_id, task_name, int(n_shot), metrics
    return None
