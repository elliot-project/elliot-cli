"""Which recipe (prompt family + inference adapter + vLLM settings) a model uses.

A recipe is everything that is model-specific: how the question is worded,
which coordinates the model answers in, and how it is run. The scorer is the
same for every recipe.

The recipe is chosen from the model name at schedule time and travels to the
compute node as the ``model_flags`` suffix (``elliot_localization:qwen35``).
A jobs CSV can name it explicitly instead, which is how checkpoints whose
path says nothing about the model (``/path/to/checkpoint-1000``) are run.
Unknown models are refused at schedule time rather than run with a guess.
"""

from __future__ import annotations

from pathlib import Path

# Settings copied from the evaluator's reviewed configs
# (``evaluator/configs/baselines/qwen35_vllm.json``); ``model_path`` and
# ``name`` are filled in per run.
RECIPES: dict[str, dict] = {
    "qwen35": {
        "adapter": "baseline_vllm",
        "prompt_family": "qwen",
        "config": {
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.85,
            "max_num_seqs": 16,
            "enforce_eager": False,
            "repetition_penalty": 1.05,
            "family": "qwen",
            "max_model_len": 32768,
        },
    },
}


def recipe_config(recipe: str, model_path: str) -> dict:
    """The adapter config for *recipe*, as the evaluator's JSON configs hold it."""
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}. Known recipes: {sorted(RECIPES)}")
    return {
        **RECIPES[recipe]["config"],
        "name": f"{recipe}:{Path(model_path).name}",
        "model_path": model_path,
    }


class LocalizationModelAdapter:
    def __init__(self, model_path: str) -> None:
        self._path = model_path

    @property
    def model_path(self) -> str:
        return self._path

    def to_contrib_flags(self) -> str:
        name = Path(self._path).name.lower()
        if "qwen3.5" in name or "qwen3_5" in name:
            return "qwen35"
        raise ValueError(
            f"elliot_localization has no recipe for {self._path!r}. Known recipes: "
            f"{sorted(RECIPES)}. Name the recipe explicitly in a jobs CSV "
            "(eval_suite = elliot_localization:<recipe>) if the model is one of them."
        )
