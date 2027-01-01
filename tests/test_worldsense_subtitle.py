"""Unit tests for the local worldsense_w_subtitle SRT parser override."""

from __future__ import annotations

import importlib.util
from importlib.resources import files
from pathlib import Path


def _load_ws_sub_utils():
    utils_path = Path(
        str(
            files("elliot_eval.resources")
            / "custom_lmms_eval_tasks"
            / "worldsense_subtitle"
            / "utils.py"
        )
    )
    spec = importlib.util.spec_from_file_location("ws_sub_utils", utils_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_subtitles_handles_blank_cues(tmp_path):
    """Reproduces WorldSense's UYkFSXsh.srt where cue 2 has no text (causing \\n\\n\\n)."""
    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:05,309\nwhat\n\n"
        "2\n00:00:05,309 --> 00:00:05,319\n\n\n"
        "3\n00:00:05,319 --> 00:00:07,789\ni was so puzzled and amazed\n\n",
        encoding="utf-8",
    )
    utils = _load_ws_sub_utils()
    subs = utils.load_subtitles(str(srt))
    assert subs == {
        (0.0, 5.309): "what",
        (5.319, 7.789): "i was so puzzled and amazed",
    }


def test_worldsense_subtitle_override_packaged_and_included():
    base = (
        files("elliot_eval.resources") / "custom_lmms_eval_tasks" / "worldsense_subtitle"
    )
    assert Path(str(base / "worldsense_subtitle.yaml")).is_file()
    assert Path(str(base / "utils.py")).is_file()
    template = (files("elliot_eval.resources") / "template.sbatch").read_text()
    assert 'LMMS_EVAL_INCLUDE_PATH="{lmms_eval_include_path}"' in template
    assert '--include_path "$LMMS_EVAL_INCLUDE_PATH"' in template
