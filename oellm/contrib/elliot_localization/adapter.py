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
# (``evaluator/configs/baselines/qwen35_vllm.json``,
# ``evaluator/configs/current/elliot_vllm.json``); ``model_path`` and ``name``
# are filled in per run.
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
    # Elliot checkpoints that answer in plain text with decimal 0-1 coordinates
    # (the SFT checkpoints): the Elliot vLLM adapter with family "elliot".
    # Needs the Elliot vLLM plugin installed (README, "Models: recipes").
    "elliot": {
        "adapter": "elliot_vllm",
        "prompt_family": "elliot",
        "config": {
            "family": "elliot",
            "max_model_len": 16384,
            "max_num_seqs": 16,
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.8,
            "enforce_eager": False,
            "repetition_penalty": 1.05,
            "max_pixels": 4194304,
            "min_pixels": 65536,
        },
    },
}

PLUGIN_DIR = Path(__file__).parent / "_vendor" / "elliot_vllm_plugin"


def checkpoint_dir(model_path: str, env: dict[str, str]) -> str:
    """A plain folder holding the checkpoint, for models that ship their own
    code (``trust_remote_code``). Transformers looks for a checkpoint's code
    files next to the resolved file, which in the HF cache is ``blobs/`` with
    hashed names, so a cached snapshot cannot load. A local folder is used as
    it is; a Hugging Face name becomes a folder of hard links (copies across
    filesystems) to its cached snapshot, made once per revision under
    ``$HF_HOME/elliot_localization/models``."""
    import os
    import shutil

    if Path(model_path).is_dir():
        return model_path
    from huggingface_hub import snapshot_download

    home = Path(env.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    snapshot = Path(
        snapshot_download(model_path, local_files_only=True, cache_dir=home / "hub")
    )
    target = (
        home
        / "elliot_localization"
        / "models"
        / f"{model_path.replace('/', '__')}@{snapshot.name[:12]}"
    )
    if not (target / ".complete").exists():
        partial = target.with_name(f"{target.name}.partial-{os.getpid()}")
        shutil.rmtree(partial, ignore_errors=True)
        for source in sorted(p for p in snapshot.rglob("*") if p.is_file()):
            dest = partial / source.relative_to(snapshot)
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source.resolve(), dest)
            except OSError:
                shutil.copy2(source.resolve(), dest)
        (partial / ".complete").touch()
        try:
            partial.rename(target)
        except OSError:  # another job made it first
            shutil.rmtree(partial, ignore_errors=True)
    return str(target)


def check_plugin(recipe: str) -> None:
    """Refuse an ``elliot`` run before loading data when vLLM cannot find the
    Elliot model plugin (it is registered through an entry point)."""
    if RECIPES[recipe]["adapter"] != "elliot_vllm":
        return
    from importlib.metadata import entry_points

    if not any(ep.name == "elliot" for ep in entry_points(group="vllm.general_plugins")):
        raise RuntimeError(
            "The elliot recipe needs the Elliot vLLM plugin in the evaluation "
            f"environment: uv pip install {PLUGIN_DIR} qwen-vl-utils"
        )


def recipe_config(
    recipe: str, model_path: str, env: dict[str, str] | None = None
) -> dict:
    """The adapter config for *recipe*, as the evaluator's JSON configs hold it.

    ``ELLIOT_LOC_MAX_NUM_SEQS`` in *env* replaces the recipe's ``max_num_seqs``
    (sequences one vLLM engine decodes at once); the config, override included,
    is recorded with the results."""
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}. Known recipes: {sorted(RECIPES)}")
    config = {
        **RECIPES[recipe]["config"],
        "name": f"{recipe}:{Path(model_path).name}",
        "model_path": model_path,
    }
    value = (env or {}).get("ELLIOT_LOC_MAX_NUM_SEQS", "").strip()
    if value:
        if not value.isdigit() or int(value) < 1:
            raise ValueError(
                f"ELLIOT_LOC_MAX_NUM_SEQS must be a positive integer, got {value!r}"
            )
        config["max_num_seqs"] = int(value)
    return config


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
        if "elliot" in name and "sft" in name:
            return "elliot"
        raise ValueError(
            f"elliot_localization has no recipe for {self._path!r}. Known recipes: "
            f"{sorted(RECIPES)}. Name the recipe explicitly in a jobs CSV "
            "(eval_suite = elliot_localization:<recipe>) if the model is one of them."
        )
