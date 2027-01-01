"""Unit tests for the custom Daily-Omni lmms-eval task."""

from __future__ import annotations

import importlib.util
from importlib.resources import files
from pathlib import Path

import pytest


def _load_daily_omni_utils():
    utils_path = Path(
        str(
            files("elliot_eval.resources")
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
            ("(C)", "C"),
            ("C.", "C"),
            ("C. Presenter speaking", "C"),
            ("**B**", "B"),
            ("The answer is B.", "B"),
            ("From the audio and video, Option: (D)", "D"),
            ("I choose C, not D", "C"),
            ("Looking at the clip, I pick A", "A"),
            ("I am not sure at all.", ""),
            ("", ""),
        ],
    )
    def test_extract_choice(self, response, expected):
        utils = _load_daily_omni_utils()
        assert utils.extract_choice(response) == expected

    def test_doc_to_text_matches_official_prompt(self):
        utils = _load_daily_omni_utils()
        prompt = utils.daily_omni_doc_to_text(SAMPLE_DOC)
        assert "based on the given video and audio together." in prompt
        assert f"Question: {SAMPLE_DOC['Question']}" in prompt
        assert f"Choices: {SAMPLE_DOC['Choice']}" in prompt
        assert "A, B, C, or D" in prompt
        assert "Don't generate any other text." in prompt

    def test_doc_to_visual_finds_extracted_video_and_audio(self, tmp_path, monkeypatch):
        utils = _load_daily_omni_utils()
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        clip_dir = tmp_path / "Daily-Omni" / "Videos" / "d6b4OmUFt7I"
        clip_dir.mkdir(parents=True)
        video = clip_dir / "d6b4OmUFt7I_video.mp4"
        audio = clip_dir / "d6b4OmUFt7I_audio.wav"
        video.write_bytes(b"fake mp4")
        audio.write_bytes(b"fake wav")
        assert utils.daily_omni_doc_to_visual(SAMPLE_DOC) == [str(video), str(audio)]

    def test_doc_to_visual_missing_video_raises(self, tmp_path, monkeypatch):
        utils = _load_daily_omni_utils()
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        with pytest.raises(FileNotFoundError, match="d6b4OmUFt7I"):
            utils.daily_omni_doc_to_visual(SAMPLE_DOC)

    def test_doc_to_visual_missing_audio_raises(self, tmp_path, monkeypatch):
        utils = _load_daily_omni_utils()
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        clip_dir = tmp_path / "Daily-Omni" / "Videos" / "d6b4OmUFt7I"
        clip_dir.mkdir(parents=True)
        (clip_dir / "d6b4OmUFt7I_video.mp4").write_bytes(b"fake mp4")
        with pytest.raises(FileNotFoundError, match="audio.*d6b4OmUFt7I"):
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
        base = files("elliot_eval.resources") / "custom_lmms_eval_tasks" / "daily_omni"
        assert Path(str(base / "daily_omni.yaml")).is_file()
        assert Path(str(base / "utils.py")).is_file()

    def test_template_passes_lmms_eval_include_path(self):
        template = (files("elliot_eval.resources") / "template.sbatch").read_text()
        assert 'LMMS_EVAL_INCLUDE_PATH="{lmms_eval_include_path}"' in template
        assert '--include_path "$LMMS_EVAL_INCLUDE_PATH"' in template
