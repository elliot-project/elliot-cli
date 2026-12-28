"""Elliot localization contrib suite (plugin protocol in ``oellm/registry.py``).

Runs the Elliot localization evaluator inside elliot-cli. Each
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


def work_dir(output_path: Path, env: dict[str, str], identity: dict) -> Path:
    """Where inference writes, chosen so that a rescheduled job resumes.

    Every ``oellm-eval schedule`` writes results to a new run folder. The
    evaluation's working folder is instead keyed by everything that determines
    its predictions (*identity*: task, model, recipe config, settings, GPU
    groups, data revision, evaluator commit) under
    ``$ELLIOT_LOC_WORK_ROOT`` or ``$EVAL_OUTPUT_DIR/elliot_localization_work``,
    so scheduling the same evaluation again continues from the predictions
    already written. Without either variable, it sits next to the results.
    """
    import hashlib

    root = env.get("ELLIOT_LOC_WORK_ROOT", "").strip()
    if not root and env.get("EVAL_OUTPUT_DIR", "").strip():
        root = str(Path(env["EVAL_OUTPUT_DIR"]) / "elliot_localization_work")
    if not root:
        return artifacts_dir(output_path)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    name = (
        f"{identity['task']}__{Path(identity['model_path']).name}__{identity['recipe']}"
    )
    return Path(root) / f"{name}__{key}"


class _WorkdirLock:
    """Refuse to let two jobs write the same working folder at once."""

    def __init__(self, workdir: Path) -> None:
        self.path = workdir / ".lock"

    def __enter__(self):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "w")  # noqa: SIM115 - held for the run
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.close()
            raise RuntimeError(
                f"Another job is already running this evaluation in {self.path.parent}"
            ) from None
        return self

    def __exit__(self, *exc) -> None:
        self.handle.close()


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
    from oellm.contrib.elliot_localization.adapter import (
        RECIPES,
        check_plugin,
        checkpoint_dir,
        recipe_config,
    )
    from oellm.contrib.elliot_localization.data import build_records, resolve_evaldata
    from oellm.contrib.elliot_localization.runner import (
        read_settings,
        run_inference,
        shard_plan,
    )

    recipe = model_flags or detect_model_flags(model_path)
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}. Known recipes: {sorted(RECIPES)}")
    check_plugin(recipe)
    settings = read_settings(env)

    source_dir, image_root = resolve_evaldata(benchmark, env)
    records = build_records(benchmark, source_dir, image_root)
    missing = sorted(
        {r["image_file"] for r in records if not Path(r["image_file"]).is_file()}
    )
    if missing:
        raise FileNotFoundError(
            f"{task}: {len(missing)} images are missing, e.g. {missing[0]}"
        )
    logger.info(
        "%s: %d queries from %s@%s",
        task,
        len(records),
        benchmark.repo,
        benchmark.revision[:8],
    )

    from oellm.contrib.elliot_localization._vendor import SOURCE_COMMIT

    adapter_config = recipe_config(recipe, model_path, env)
    if RECIPES[recipe]["adapter"] == "elliot_vllm":  # ships its own model code
        adapter_config["model_path"] = checkpoint_dir(model_path, env)
    groups = shard_plan(env, adapter_config)
    workdir = work_dir(
        output_path,
        env,
        {
            "task": task,
            "model_path": model_path,
            "recipe": recipe,
            "adapter_config": adapter_config,
            "settings": settings,
            "gpu_groups": len(groups),
            "evaldata_revision": benchmark.revision,
            "evaluator_commit": SOURCE_COMMIT,
        },
    )
    logger.info("%s: working folder %s", task, workdir)
    with _WorkdirLock(workdir):
        rows = run_inference(
            records=records,
            adapter=RECIPES[recipe]["adapter"],
            adapter_config=adapter_config,
            prompt_family=RECIPES[recipe]["prompt_family"],
            settings=settings,
            workdir=workdir,
            env=env,
        )
        official_gt = metrics.official_gt_path(
            benchmark.dataset, benchmark.protocol, (image_root, source_dir)
        )
        scores = metrics.score(rows, workdir, official_gt)
        (workdir / "scores.json").write_text(
            json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    (group,) = scores["datasets"].values()

    # Nested breakdowns (GUI accuracy by element type and source) become flat
    # numeric keys, e.g. ``by_type.icon``; elliot-cli results hold numbers only.
    task_results = {}
    for key, value in group["metrics"].items():
        if isinstance(value, dict):
            task_results.update({f"{key}.{k}": v for k, v in value.items()})
        else:
            task_results[key] = value
    diag = group["diagnostics"]
    task_results["parse_rate"] = diag["nonempty_predictions"] / diag["samples"]
    task_results["error_rate"] = diag["errors"] / diag["samples"]
    if diag["errors"]:
        logger.warning(
            "%d/%d queries failed in the model call and score as wrong",
            diag["errors"],
            diag["samples"],
        )

    from oellm.contrib.elliot_localization._vendor import tasks

    result = {
        "model_name_or_path": model_path,
        "results": {task: task_results},
        "configs": {task: {"num_fewshot": n_shot}},
        RESULTS_KEY: {
            "recipe": recipe,
            "prompt_family": RECIPES[recipe]["prompt_family"],
            "prompt_protocol": tasks.LOCALIZATION_PROTOCOL_ID,
            "evaluator_commit": SOURCE_COMMIT,
            "evaldata": f"{benchmark.repo}@{benchmark.revision}",
            "settings": settings,
            "gpu_groups": groups,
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
