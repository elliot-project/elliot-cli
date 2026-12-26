"""LMMS_MODEL_ADAPTERS must name adapters the pinned lmms-eval registers."""

import json
from unittest.mock import patch

import pytest

from elliot_eval.constants import (
    LMMS_MODEL_ADAPTERS,
    LMMS_MODEL_TYPE_ADAPTERS,
    detect_lmms_model_type,
)

# The real function: conftest replaces it in every test so none goes online.
from elliot_eval.constants import _hub_config_file as real_hub_config_file

# Registry of lmms-eval 0.7.4, which docs/VENV.md installs. Regenerate from
# that venv with:
#   python -c "import json, lmms_eval.models as m; print(json.dumps(sorted(
#       set(m.MODEL_REGISTRY_V2.list_model_names()) | set(m.AVAILABLE_SIMPLE_MODELS))))"
PINNED_LMMS_EVAL_ADAPTERS = frozenset(
    [
        "aero",
        "aero_realtime_vllm",
        "aero_realtime_vllm_chat",
        "aria",
        "async_hf",
        "async_hf_model",
        "async_openai",
        "async_openai_compatible",
        "async_openai_compatible_chat",
        "audio_flamingo_3",
        "auroracap",
        "bagel",
        "bagel_lmms_engine",
        "bagel_umm",
        "bagel_unig2u",
        "baichuan_omni",
        "batch_gpt4",
        "cambrians",
        "cambrians_vsc",
        "cambrians_vsc_streaming",
        "cambrians_vsr",
        "claude",
        "cogvlm2",
        "cosmos_wm",
        "dummy",
        "dummy_video_reader",
        "egogpt",
        "fastvideo",
        "from_log",
        "fuyu",
        "gemini",
        "gemini_api",
        "gemma3",
        "gemma4",
        "generation_api",
        "glm4v",
        "gpt4o_audio",
        "gpt4v",
        "huggingface",
        "idefics2",
        "illume_plus",
        "instructblip",
        "internvideo2",
        "internvideo2_5",
        "internvl",
        "internvl2",
        "internvl3",
        "internvl3_5",
        "internvl_hf",
        "kimi_audio",
        "lfm2_5_vl",
        "litellm",
        "litellm_chat",
        "litellm_compatible",
        "llama4_scout",
        "llama_vid",
        "llama_vision",
        "llava",
        "llava_hf",
        "llava_onevision",
        "llava_onevision1_5",
        "llava_onevision2",
        "llava_onevision_moviechat",
        "llava_sglang",
        "llava_vid",
        "longva",
        "longvila",
        "ltx_video",
        "magi1_wm",
        "mantis",
        "minicpm_o",
        "minicpm_v",
        "minimonkey",
        "mistral3_vl",
        "mmada",
        "moviechat",
        "mplug_owl_video",
        "nanovlm",
        "neo_ov",
        "ola",
        "omnivinci",
        "openai",
        "openai_compatible",
        "openai_compatible_chat",
        "oryx",
        "ovis_u1",
        "penguinvl",
        "phi3v",
        "phi4_multimodal",
        "plm",
        "qwen2_5_omni",
        "qwen2_5_vl",
        "qwen2_audio",
        "qwen2_vl",
        "qwen3_5",
        "qwen3_6",
        "qwen3_omni",
        "qwen3_vl",
        "qwen_image_edit",
        "qwen_vl",
        "qwen_vl_api",
        "reka",
        "ross",
        "sam3",
        "sglang",
        "sglang-diffusion",
        "sglang-wan",
        "sglang_diffusion",
        "sglang_wan",
        "slime",
        "srt_api",
        "thyme",
        "tinyllava",
        "uni_moe_2_omni",
        "videoChatGPT",
        "video_llava",
        "video_salmonn_2",
        "videochat2",
        "videochat_flash",
        "videollama3",
        "vila",
        "vita",
        "vllm",
        "vllm-omni",
        "vllm-omni-api",
        "vllm_generate",
        "vllm_omni",
        "vllm_omni_api",
        "vllm_omni_client",
        "vora",
        "vqtoken",
        "wan2_1_t2i",
        "wan2_1_t2v",
        "wan2_2",
        "wan2_2_t2v",
        "whisper",
        "whisper_tt",
        "whisper_vllm",
        "xcomposer2_4KHD",
        "xcomposer2d5",
    ]
)


def test_every_mapped_adapter_exists_in_the_pinned_registry():
    mapped = {adapter for _, adapter in LMMS_MODEL_ADAPTERS}
    mapped |= set(LMMS_MODEL_TYPE_ADAPTERS.values())
    missing = sorted(mapped - PINNED_LMMS_EVAL_ADAPTERS)
    assert not missing, (
        f"LMMS_MODEL_ADAPTERS routes to adapters the pinned lmms-eval does not "
        f"register: {missing}"
    )


@pytest.mark.parametrize(
    "model, adapter",
    [
        ("HuggingFaceM4/idefics2-8b", "idefics2"),
        ("llava-hf/llava-interleave-qwen-0.5b-hf", "llava_hf"),
        ("Qwen/Qwen2.5-Omni-7B", "qwen2_5_omni"),
        ("openai/whisper-large-v3", "whisper"),
        ("moonshotai/Kimi-Audio-7B-Instruct", "kimi_audio"),
    ],
)
def test_model_families_route_to_registered_adapters(model, adapter):
    assert detect_lmms_model_type(model) == adapter


@pytest.mark.parametrize(
    "model", ["HuggingFaceTB/SmolVLM-256M-Instruct", "HuggingFaceM4/Idefics3-8B-Llama3"]
)
def test_idefics3_family_is_refused_at_schedule_time(model):
    """No adapter in the pinned lmms-eval can run Idefics3 checkpoints with
    transformers<4.50; refusing here beats a headless model on the node."""
    with pytest.raises(ValueError):
        detect_lmms_model_type(model)


def _checkpoint(tmp_path, model_type, name="run-7"):
    """A local checkpoint whose config.json names its model type."""
    path = tmp_path / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(path)


# Model types as the hub configs of these models give them.
@pytest.mark.parametrize(
    "model_type, adapter",
    [
        ("qwen3_vl", "qwen3_vl"),  # Qwen3-VL-2B-Instruct
        ("qwen3_vl_moe", "qwen3_vl"),  # Qwen3-VL-30B-A3B-Instruct
        ("qwen3_5", "qwen3_vl"),  # Qwen3.5-2B, Qwen3.6-27B, Qwen3.8-27B
        ("qwen3_5_moe", "qwen3_vl"),  # Qwen3.6-35B-A3B
        ("qwen3_omni_moe", "qwen3_omni"),  # Qwen3-Omni-30B-A3B-Instruct
        ("qwen2_5_vl", "qwen2_5_vl"),
        ("qwen2_vl", "qwen2_vl"),
        ("qwen2_5_omni", "qwen2_5_omni"),
        ("qwen2_audio", "qwen2_audio"),
    ],
)
def test_the_config_picks_the_class_of_a_qwen_checkpoint(tmp_path, model_type, adapter):
    """A fine-tuned checkpoint's directory name says nothing; its config does."""
    assert detect_lmms_model_type(_checkpoint(tmp_path, model_type)) == adapter


def test_the_config_wins_over_the_name(tmp_path):
    model = _checkpoint(tmp_path, "qwen3_5", name="qwen2.5-vl-finetuned")
    assert detect_lmms_model_type(model) == "qwen3_vl"


@pytest.mark.parametrize(
    "model_type",
    [
        "qwen4_moe",  # Qwen4-35B-A3B
        "qwen4_exp",  # Qwen3.8-Flash-Next
        "qwen3_5_moe_text",  # Qwen3.8-2.4T-A95B, text only
        "qwen3",  # Qwen3-8B, text only
    ],
)
def test_a_qwen_model_type_without_a_class_is_refused(tmp_path, model_type):
    """A new Qwen family is refused, never sent to an older class."""
    with pytest.raises(ValueError, match=f"model type '{model_type}'"):
        detect_lmms_model_type(_checkpoint(tmp_path, model_type))


def test_a_plain_qwen_model_type_goes_by_the_name(tmp_path):
    """The 2023 Qwen-VL's remote-code config says only "qwen", like the
    text-only Qwen 1. (The name patterns see the whole path, and pytest names
    tmp_path after the test, so this test's name must not contain one.)"""
    model = _checkpoint(tmp_path, "qwen", name="Qwen-VL-Chat")
    assert detect_lmms_model_type(model) == "qwen_vl"
    with pytest.raises(ValueError, match="Cannot auto-detect"):
        detect_lmms_model_type(_checkpoint(tmp_path, "qwen", name="Qwen-7B"))


def test_an_unreadable_config_falls_back_to_the_name(tmp_path):
    path = tmp_path / "Qwen3-VL-2B-Instruct"
    path.mkdir()
    (path / "config.json").write_text("{not json")
    assert detect_lmms_model_type(str(path)) == "qwen3_vl"


@pytest.mark.parametrize(
    "model, adapter",
    [
        ("Qwen/Qwen3-VL-2B-Instruct", "qwen3_vl"),
        ("Qwen/Qwen3.5-2B", "qwen3_vl"),
        ("Qwen/Qwen3.6-27B", "qwen3_vl"),
        ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "qwen3_omni"),
        ("Qwen/Qwen-VL-Chat", "qwen_vl"),
        ("Qwen/Qwen2.5-VL-7B-Instruct", "qwen2_5_vl"),
    ],
)
def test_without_a_config_the_name_decides(model, adapter):
    assert detect_lmms_model_type(model) == adapter


@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen3.8-27B",  # a Qwen3.5 model, but Qwen3.8-Flash-Next is not
        "Qwen/Qwen2.5-7B-Instruct",  # text only; used to go to qwen_vl
    ],
)
def test_without_a_config_an_unclear_qwen_name_is_refused(model):
    with pytest.raises(ValueError, match="Cannot auto-detect"):
        detect_lmms_model_type(model)


@pytest.mark.parametrize(
    "model, model_type, adapter",
    [
        ("Qwen/Qwen3.8-27B", "qwen3_5", "qwen3_vl"),
        ("Qwen/Qwen3.8-Flash-Next", "qwen4_exp", None),
        ("Qwen/Qwen4-35B-A3B", "qwen4_moe", None),
    ],
)
def test_a_hub_model_is_routed_by_its_config(
    tmp_path, monkeypatch, model, model_type, adapter
):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": model_type}))
    monkeypatch.setattr("elliot_eval.constants._hub_config_file", lambda m: str(config))
    if adapter is None:
        with pytest.raises(ValueError, match="No lmms-eval class is known"):
            detect_lmms_model_type(model)
    else:
        assert detect_lmms_model_type(model) == adapter


def test_each_model_is_looked_up_once(tmp_path, monkeypatch):
    """A run asks for every job row; a model with 25 tasks must not mean 25
    requests to the hub."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "qwen3_5"}))
    asked = []
    monkeypatch.setattr(
        "elliot_eval.constants._hub_config_file", lambda m: asked.append(m) or str(config)
    )
    for _ in range(3):
        assert detect_lmms_model_type("Qwen/Qwen3.8-27B") == "qwen3_vl"
    assert asked == ["Qwen/Qwen3.8-27B"]


def test_only_the_config_is_fetched_from_the_hub(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    with patch("huggingface_hub.hf_hub_download", return_value="/c/config.json") as fetch:
        assert (
            real_hub_config_file("Qwen/Qwen3.8-27B,revision=abc123") == "/c/config.json"
        )
    fetch.assert_called_once_with(
        repo_id="Qwen/Qwen3.8-27B",
        filename="config.json",
        revision="abc123",
        cache_dir=tmp_path / "hub",
    )


def test_no_config_when_the_hub_has_none_or_the_path_is_local():
    with patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")):
        assert real_hub_config_file("Qwen/Qwen3.8-27B") is None
    with patch("huggingface_hub.hf_hub_download") as fetch:
        assert real_hub_config_file("/checkpoints/run-7") is None
        assert real_hub_config_file("./run-7/step-500") is None
    fetch.assert_not_called()
