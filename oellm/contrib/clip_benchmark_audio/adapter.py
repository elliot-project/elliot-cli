"""Model adapter for CLIP_benchmark audio (CLAP / CLAP2) dual encoders."""

from __future__ import annotations

import os

from oellm.core.base_model_adapter import BaseModelAdapter

# Hugging Face repo IDs of LAION-CLAP HTSAT checkpoints that CLIP_benchmark loads
# via OpenCLIP's native ``clap`` backend (model_name, pretrained).
_HTSAT_HF_ALIASES: dict[str, tuple[str, str]] = {
    "laion/clap-htsat-unfused": ("CLAP-HTSAT-tiny-Roberta-base", "laion"),
    "laion/clap-htsat-fused": ("CLAP-HTSAT-tiny-Roberta-base-fused", "laion"),
}


class ClipBenchmarkAudioAdapter(BaseModelAdapter):
    """Resolves a model path to CLIP_benchmark's audio backend and model spec.

    Routing rules:
    - ``laion/clap-htsat-unfused`` / ``laion/clap-htsat-fused`` or OpenCLIP
      ``CLAP-HTSAT-*`` architecture specs route to ``model_type="clap"``.
    - CLAP2 / OpenCLIP NaFlex audio checkpoints (``laion/clap2-*``,
      ``hf-hub:*``, ``local-dir:*``, local directories, or other OpenCLIP
      ``<arch>,<pretrained>`` specs) route to ``model_type="clap2"``.
    """

    def __init__(self, model_path: str) -> None:
        self._path = model_path

    @property
    def model_path(self) -> str:
        return self._path

    def to_contrib_flags(self) -> str:
        lowered = self._path.strip().lower()
        if lowered in _HTSAT_HF_ALIASES or "clap-htsat" in lowered:
            return "clap"
        return "clap2"

    def to_model_and_pretrained(self) -> tuple[str, str]:
        path = self._path.strip()
        lowered = path.lower()
        if lowered in _HTSAT_HF_ALIASES:
            return _HTSAT_HF_ALIASES[lowered]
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
