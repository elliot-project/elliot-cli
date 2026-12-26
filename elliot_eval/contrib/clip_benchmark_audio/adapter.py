"""Model adapter for CLIP_benchmark audio (CLAP / CLAP2) dual encoders."""

from __future__ import annotations

from elliot_eval.contrib.clip_benchmark_image.adapter import parse_model_spec
from elliot_eval.core.base_model_adapter import BaseModelAdapter

_HTSAT_HF_ALIASES: dict[str, tuple[str, str]] = {
    "laion/clap-htsat-unfused": ("CLAP-HTSAT-tiny-Roberta-base", "laion"),
    "laion/clap-htsat-fused": ("CLAP-HTSAT-tiny-Roberta-base-fused", "laion"),
}


class ClipBenchmarkAudioAdapter(BaseModelAdapter):
    def __init__(self, model_path: str) -> None:
        self._path = model_path

    @property
    def model_path(self) -> str:
        return self._path

    def to_contrib_flags(self) -> str:
        lowered = self._path.strip().lower()
        return (
            "clap"
            if (lowered in _HTSAT_HF_ALIASES or "clap-htsat" in lowered)
            else "clap2"
        )

    def to_model_and_pretrained(self) -> tuple[str, str]:
        lowered = self._path.strip().lower()
        if lowered in _HTSAT_HF_ALIASES:
            return _HTSAT_HF_ALIASES[lowered]
        return parse_model_spec(self._path)

    def to_lm_eval_args(self) -> str:
        return f"pretrained={self._path}"

    def to_lmms_eval_args(self) -> str:
        return f"pretrained={self._path}"
