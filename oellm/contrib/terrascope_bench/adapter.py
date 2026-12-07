"""TerraScope-Bench model adapter.

TerraScope's inference script loads the model with
``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`` and
calls ``model.predict_forward_with_grounding()``, a method that only
TerraScope's remote code defines. Any other model either fails to load or
fails on every question, which the script records as an empty answer — a
silent score of 0. Only TerraScope checkpoints are therefore mapped to a
backend; every other model maps to ``None`` and ``run()`` refuses it.
"""

from __future__ import annotations

from pathlib import Path

from oellm.core.base_model_adapter import BaseModelAdapter

TERRASCOPE_MODEL_TYPE = "terrascope"

_GROUNDING_METHOD = "def predict_forward_with_grounding("


class TerraScopeBenchModelAdapter(BaseModelAdapter):
    """Maps a model path to the inference backend of TerraScope's script."""

    def __init__(self, model_path: str) -> None:
        self._path = model_path

    @property
    def model_path(self) -> str:
        return self._path

    def to_lm_eval_args(self) -> str:
        # Unused: the suite runs TerraScope's own script, not lm-eval.
        return f"pretrained={self._path},trust_remote_code=True"

    def to_lmms_eval_args(self) -> str:
        # Unused: see to_lm_eval_args().
        return f"pretrained={self._path}"

    def to_contrib_flags(self) -> str | None:
        """``"terrascope"`` for a TerraScope checkpoint, ``None`` for anything else.

        - A local checkpoint directory qualifies when its remote code defines
          ``predict_forward_with_grounding`` (whatever the folder is called).
        - A Hub id or a path that does not exist here qualifies when its last
          component contains ``terrascope`` (e.g. ``sy1998/TerraScope``).
        """
        local = Path(self._path).expanduser()
        if local.is_dir():
            return TERRASCOPE_MODEL_TYPE if defines_grounding_api(local) else None
        name = self._path.rstrip("/").rsplit("/", 1)[-1].lower()
        return TERRASCOPE_MODEL_TYPE if "terrascope" in name else None


def defines_grounding_api(model_dir: Path) -> bool:
    """Whether the remote code in *model_dir* defines predict_forward_with_grounding."""
    for py_file in sorted(model_dir.glob("*.py")):
        try:
            if _GROUNDING_METHOD in py_file.read_text(errors="ignore"):
                return True
        except OSError:
            continue
    return False


def unsupported_model_message(model_path: str) -> str:
    return (
        f"TerraScope-Bench cannot evaluate {model_path!r}. The benchmark runs "
        "TerraScope's own inference script "
        "(projects/terrascope/evaluation/infer_terrascope_bench.py), which supports "
        "TerraScope checkpoints only: models whose remote code defines "
        "predict_forward_with_grounding(). Any other model would fail on every "
        "question and score 0. Pass a Hub id whose name contains 'terrascope' or "
        "a local TerraScope checkpoint directory; see "
        "oellm/contrib/terrascope_bench/README.md."
    )
