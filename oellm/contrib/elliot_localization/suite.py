"""Elliot localization contrib suite (plugin protocol in ``oellm/registry.py``).

Runs the Elliot localization evaluator
(https://github.com/oshapio/elliot-localization-eval) inside elliot-cli. Each
task is one benchmark from ``benchmarks.py``; the model-specific part
(prompt family, inference adapter, vLLM settings) is a recipe from
``adapter.py``.

One ``run()`` call:

1. resolves the annotations and images (``data.py``),
2. builds one record per query, as the evaluator's manifests do,
3. runs the evaluator's own inference loop with the recipe (``runner.py``),
4. scores the predictions with the evaluator's scorer (``metrics.py``),
5. writes the elliot-cli results JSON to ``output_path``.

Everything the evaluator itself would write is kept next to the results, in
``<output stem>.elliot_localization/``: the frozen inputs, every prediction
with its raw model response, and ``scores.json`` in the evaluator's layout.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SUITE_NAME = "elliot_localization"

# Optional: ELLIOT_LOC_EVALDATA_DIR (an extracted EvalData directory).
CLUSTER_ENV_VARS: list[str] = []

from oellm.contrib.elliot_localization.benchmarks import (  # noqa: E402
    BENCHMARKS,
    EVALDATA_REVISION,
    get_benchmark,
)
from oellm.contrib.elliot_localization.task import TASK_GROUPS  # noqa: E402, F401

RESULTS_KEY = "elliot_localization"


def detect_model_flags(model_path: str) -> str | None:
    """The recipe for *model_path*; raises for models without one."""
    from oellm.contrib.elliot_localization.adapter import LocalizationModelAdapter

    return LocalizationModelAdapter(model_path).to_contrib_flags()


def artifacts_dir(output_path: Path) -> Path:
    return output_path.parent / f"{output_path.stem}.elliot_localization"


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate *task* and write a lmms-eval-compatible JSON to *output_path*."""
    benchmark = get_benchmark(task)
    if n_shot != 0:
        raise ValueError(f"{task} is zero-shot only, got n_shot={n_shot}")

    from oellm.contrib.elliot_localization import metrics
    from oellm.contrib.elliot_localization.adapter import RECIPES, recipe_config
    from oellm.contrib.elliot_localization.data import build_records, resolve_evaldata
    from oellm.contrib.elliot_localization.runner import read_settings, run_inference

    recipe = model_flags or detect_model_flags(model_path)
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}. Known recipes: {sorted(RECIPES)}")
    settings = read_settings(env)

    annotations, image_root = resolve_evaldata(benchmark, env)
    records = build_records(benchmark, annotations, image_root)
    logger.info("%s: %d queries from %s", task, len(records), annotations)

    workdir = artifacts_dir(output_path)
    rows = run_inference(
        records=records,
        adapter=RECIPES[recipe]["adapter"],
        adapter_config=recipe_config(recipe, model_path),
        prompt_family=RECIPES[recipe]["prompt_family"],
        settings=settings,
        workdir=workdir,
    )

    scores = metrics.score(rows, workdir)
    (workdir / "scores.json").write_text(
        json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (group,) = scores["datasets"].values()

    task_results = dict(group["metrics"])
    diag = group["diagnostics"]
    task_results["parse_rate"] = diag["nonempty_predictions"] / diag["samples"]
    task_results["error_rate"] = diag["errors"] / diag["samples"]
    if diag["errors"]:
        logger.warning(
            "%d/%d queries failed in the model call and score as wrong",
            diag["errors"],
            diag["samples"],
        )

    from oellm.contrib.elliot_localization._vendor import SOURCE_COMMIT, tasks

    result = {
        "model_name_or_path": model_path,
        "results": {task: task_results},
        "configs": {task: {"num_fewshot": n_shot}},
        RESULTS_KEY: {
            "recipe": recipe,
            "prompt_family": RECIPES[recipe]["prompt_family"],
            "prompt_protocol": tasks.LOCALIZATION_PROTOCOL_ID,
            "evaluator_commit": SOURCE_COMMIT,
            "evaldata_revision": EVALDATA_REVISION,
            "settings": settings,
            "diagnostics": diag,
            "artifacts": str(workdir),
        },
    }
    if settings["limit"]:
        result["config"] = {"limit": settings["limit"]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "%s: %s = %.4f (%d queries)",
        task,
        benchmark.metric,
        task_results[benchmark.metric],
        diag["samples"],
    )


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    """Claim *data* if it is this suite's results JSON, else return None."""
    if RESULTS_KEY not in data:
        return None
    for task_name, task_results in data.get("results", {}).items():
        benchmark = BENCHMARKS.get(task_name)
        if benchmark is None or not isinstance(task_results, dict):
            continue
        if benchmark.metric not in task_results:
            continue
        model_id = data.get("model_name_or_path", "unknown")
        n_shot = data.get("configs", {}).get(task_name, {}).get("num_fewshot", 0)
        metrics = {
            k: float(v)
            for k, v in task_results.items()
            if isinstance(v, int | float) and not isinstance(v, bool)
        }
        return model_id, task_name, int(n_shot), metrics
    return None
