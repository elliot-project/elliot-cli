"""TerraScope-Bench model adapter: picks the inference backend for a model.

- ``terrascope``: TerraScope checkpoints, run with TerraScope's own
  ``infer_terrascope_bench.py``. That script calls
  ``model.predict_forward_with_grounding()``, which only TerraScope's remote
  code defines, so no other model can use it.
- ``vlm``: every other model, run by :mod:`elliot_eval.contrib.terrascope_bench.vlm`
  through transformers' ``AutoModelForImageTextToText`` under the paper's
  protocol for its baselines. A checkpoint transformers cannot load that way
  fails the job; it is never scored 0.
"""

from __future__ import annotations

from pathlib import Path

from elliot_eval.core.base_model_adapter import BaseModelAdapter

TERRASCOPE_MODEL_TYPE = "terrascope"
VLM_MODEL_TYPE = "vlm"
BACKENDS = (TERRASCOPE_MODEL_TYPE, VLM_MODEL_TYPE)

_GROUNDING_METHOD = "def predict_forward_with_grounding("


class TerraScopeBenchModelAdapter(BaseModelAdapter):
    """Maps a model path to a TerraScope-Bench inference backend."""

    def __init__(self, model_path: str) -> None:
        self._path = model_path

    @property
    def model_path(self) -> str:
        return self._path

    def to_lm_eval_args(self) -> str:
        # Unused: the suite runs its own backends, not lm-eval.
        return f"pretrained={self._path},trust_remote_code=True"

    def to_lmms_eval_args(self) -> str:
        # Unused: see to_lm_eval_args().
        return f"pretrained={self._path}"

    def to_contrib_flags(self) -> str:
        """``"terrascope"`` for a TerraScope checkpoint, ``"vlm"`` for anything else.

        - A local checkpoint directory is TerraScope when its remote code
          defines ``predict_forward_with_grounding`` (whatever the folder is
          called).
        - A Hub id or a path that does not exist here is TerraScope when its
          last component contains ``terrascope`` (e.g. ``sy1998/TerraScope``).
        """
        local = Path(self._path).expanduser()
        if local.is_dir():
            is_terrascope = defines_grounding_api(local)
        else:
            name = self._path.rstrip("/").rsplit("/", 1)[-1].lower()
            is_terrascope = "terrascope" in name
        return TERRASCOPE_MODEL_TYPE if is_terrascope else VLM_MODEL_TYPE


def defines_grounding_api(model_dir: Path) -> bool:
    """Whether the remote code in *model_dir* defines predict_forward_with_grounding."""
    for py_file in sorted(model_dir.glob("*.py")):
        try:
            if _GROUNDING_METHOD in py_file.read_text(errors="ignore"):
                return True
        except OSError:
            continue
    return False


def unknown_backend_message(model_path: str, model_flags: str | None) -> str:
    return (
        f"TerraScope-Bench got backend {model_flags!r} for {model_path!r}; "
        f"expected one of {', '.join(BACKENDS)}. See "
        "elliot_eval/contrib/terrascope_bench/README.md."
    )
