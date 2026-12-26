"""Model adapter for CLIP_benchmark image dual encoders."""

from __future__ import annotations

import os

from elliot_eval.core.base_model_adapter import BaseModelAdapter


def parse_model_spec(model_path: str) -> tuple[str, str]:
    """Resolve a model path into ``(model_name, pretrained)`` for CLIP_benchmark."""
    path = model_path.strip()
    assert path, "model_path must not be empty"
    if path.startswith(("hf-hub:", "local-dir:")):
        return path, ""
    if os.path.isdir(path):
        return f"local-dir:{path}", ""
    if "," in path and not path.startswith("/"):
        arch, pretrained = path.split(",", 1)
        return arch.strip(), pretrained.strip()
    return f"hf-hub:{path}", ""


class ClipBenchmarkImageAdapter(BaseModelAdapter):
    def __init__(self, model_path: str) -> None:
        self._path = model_path

    @property
    def model_path(self) -> str:
        return self._path

    def to_model_and_pretrained(self) -> tuple[str, str]:
        return parse_model_spec(self._path)

    def to_lm_eval_args(self) -> str:
        return f"pretrained={self._path}"

    def to_lmms_eval_args(self) -> str:
        return f"pretrained={self._path}"

    def to_contrib_flags(self) -> str | None:
        return None
