"""Unit tests for the custom Daily-Omni lmms-eval task."""

from __future__ import annotations

import importlib.util
from importlib.resources import files
from pathlib import Path

import pytest


def _load_daily_omni_utils():
    utils_path = Path(
        str(
            files("oellm.resources")
            / "custom_lmms_eval_tasks"
            / "daily_omni"
            / "utils.py"
        )
    )
    spec = importlib.util.spec_from_file_location("daily_omni_utils", utils_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SAMPLE_DOC = {
    "Question": "Which sound accompanies the sign?",
    "Choice": [
        "A. Dog barking",
        "B. Bell ringing",
        "C. Presenter speaking",
        "D. Music playing",
    ],
    "Answer": "C",
    "video_id": "d6b4OmUFt7I",
    "Type": "AV Event Alignment",
    "video_duration": "30s",
}


class TestDailyOmniUtils:
    @pytest.mark.parametrize(
        "response,expected",
        [
            ("C", "C"),
            ("c", "C"),
            ("(C)", "C"),
            ("C.", "C"),
            ("C. Presenter speaking", "C"),
            ("**B**", "B"),
            ("The answer is B.", "B"),
            ("Based on the audio and video, Option: (D)", "D"),
            ("Looking at the clip, I pick A", "A"),
            ("Presenter speaking", "C"),
            ("I am not sure at all.", ""),
            ("", ""),
        ],
    )
    def test_extract_choice(self, response, expected):
        utils = _load_daily_omni_utils()
        assert utils.extract_choice(response, SAMPLE_DOC["Choice"]) == expected

    def test_doc_to_text_includes_question_and_choices(self):
        utils = _load_daily_omni_utils()
        prompt = utils.daily_omni_doc_to_text(SAMPLE_DOC)
        assert SAMPLE_DOC["Question"] in prompt
        for choice in SAMPLE_DOC["Choice"]:
            assert choice in prompt
        assert "A, B, C, or D" in prompt

    def test_doc_to_visual_finds_extracted_video(self, tmp_path, monkeypatch):
        utils = _load_daily_omni_utils()
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        video = (
            tmp_path / "Daily-Omni" / "Videos" / "d6b4OmUFt7I" / "d6b4OmUFt7I_video.mp4"
        )
        video.parent.mkdir(parents=True)
        video.write_bytes(b"fake mp4")
        assert utils.daily_omni_doc_to_visual(SAMPLE_DOC) == [str(video)]

    def test_doc_to_visual_missing_raises(self, tmp_path, monkeypatch):
        utils = _load_daily_omni_utils()
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        with pytest.raises(FileNotFoundError, match="d6b4OmUFt7I"):
            utils.daily_omni_doc_to_visual(SAMPLE_DOC)

    def test_process_and_aggregate_results(self):
        utils = _load_daily_omni_utils()
        r1 = utils.daily_omni_process_results(SAMPLE_DOC, ["C"])["daily_omni_acc"]
        r2 = utils.daily_omni_process_results(SAMPLE_DOC, ["A"])["daily_omni_acc"]
        r3 = utils.daily_omni_process_results(SAMPLE_DOC, [""])["daily_omni_acc"]
        assert r1["score"] == 1.0
        assert r2["score"] == 0.0
        assert r3["score"] == 0.0
        assert utils.daily_omni_aggregate_results([r1, r2]) == pytest.approx(0.5)
        assert utils.daily_omni_aggregate_results([]) == 0.0


class TestDailyOmniPackaging:
    def test_yaml_and_utils_shipped_in_resources(self):
        base = files("oellm.resources") / "custom_lmms_eval_tasks" / "daily_omni"
        assert Path(str(base / "daily_omni.yaml")).is_file()
        assert Path(str(base / "utils.py")).is_file()

    def test_template_passes_lmms_eval_include_path(self):
        template = (files("oellm.resources") / "template.sbatch").read_text()
        assert 'LMMS_EVAL_INCLUDE_PATH="{lmms_eval_include_path}"' in template
        assert '--include_path "$LMMS_EVAL_INCLUDE_PATH"' in template
