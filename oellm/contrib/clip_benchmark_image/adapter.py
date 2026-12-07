"""Model adapter for CLIP_benchmark image dual encoders."""

from __future__ import annotations

import os

from oellm.core.base_model_adapter import BaseModelAdapter


class ClipBenchmarkImageAdapter(BaseModelAdapter):
    """Resolves a model path into ``(model_name, pretrained)`` for CLIP_benchmark.

    Accepted forms:
    - ``hf-hub:<org/repo>`` or ``local-dir:<path>``: passed through as-is.
    - Existing local directory: wrapped as ``local-dir:<path>``.
    - Comma-separated ``<arch>,<pretrained>`` (e.g. ``ViT-B-32,openai``): split
      into OpenCLIP architecture and pretrained tag.
    - Bare Hugging Face repo ID (e.g. ``laion/CLIP-ViT-B-32-laion2B-s34B-b79K``):
      prefixed with ``hf-hub:``.
    """

    def __init__(self, model_path: str) -> None:
        self._path = model_path

    @property
    def model_path(self) -> str:
        return self._path

    def to_model_and_pretrained(self) -> tuple[str, str]:
        path = self._path.strip()
        if path.startswith(("hf-hub:", "local-dir:")):
            return path, ""
        if os.path.isdir(path):
            return f"local-dir:{path}", ""
        if "," in path and not path.startswith("/"):
            arch, pretrained = path.split(",", 1)
            return arch.strip(), pretrained.strip()
        return f"hf-hub:{path}", ""

    def to_lm_eval_args(self) -> str:
        return f"pretrained={self._path}"

    def to_lmms_eval_args(self) -> str:
        return f"pretrained={self._path}"

    def to_contrib_flags(self) -> str | None:
        return None
