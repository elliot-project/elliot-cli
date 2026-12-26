"""Per-row lmms-eval settings in the job script: thinking off for the Qwen3
classes, a placeholder OpenAI key for tasks that load an unused judge, and a
token limit Whisper can take.

The tests render a real script through `schedule_evals` for several rows in
one array task and run it against a stub `python`, which records what each
lmms-eval call received. A row's settings must not leak into the next row.
"""

import logging
import os
import stat
import subprocess
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from elliot_eval.scheduler import schedule_evals

# stub for `python -m lmms_eval`: logs class, model args, task and the key it
# sees, then writes a result where lmms-eval would
HARNESS = """#!/bin/bash
for arg in "$@"; do
    case "$prev" in
        --model) model="$arg" ;;
        --model_args) model_args="$arg" ;;
        --tasks) tasks="$arg" ;;
        --gen_kwargs) gen_kwargs="$arg" ;;
        --output_path) mkdir -p "$arg/model" && touch "$arg/model/1_results.json" ;;
    esac
    prev="$arg"
done
printf '%s\\t%s\\t%s\\t%s\\n' "$model" "$model_args" "$tasks" \\
    "${OPENAI_API_KEY-<unset>}" >> "$LAUNCH_LOG"
printf '%s\\t%s\\n' "$tasks" "${gen_kwargs-<unset>}" >> "$LAUNCH_LOG.gen_kwargs"
exit 0
"""


@pytest.fixture(autouse=True)
def _restore_root_logger():
    # schedule_evals reconfigures the root logger; restore it for later tests
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def _stub(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _run(
    tmp_path: Path,
    rows: list[tuple[str, str, str]],
    env: dict[str, str],
    system: str = "Linux",
    gen_kwargs: str | None = None,
):
    """Run the job script for (model, task, class) rows on `system` (what
    `uname -s` prints); return each call's (class, model args, task,
    OPENAI_API_KEY) in the order they ran."""
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "activate").write_text(f'export PATH="{venv}/bin:$PATH"\n')
    _stub(venv / "bin" / "python", HARNESS)
    tools = tmp_path / "tools"
    tools.mkdir()
    _stub(tools / "uname", f"#!/bin/bash\necho {system}\n")
    jobs = tmp_path / "jobs_in.csv"
    pd.DataFrame(
        [
            {"model_path": m, "task_path": t, "n_shot": 0, "eval_suite": f"lmms_eval:{c}"}
            for m, t, c in rows
        ]
    ).to_csv(jobs, index=False)
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        # keep the rows in the given order (the scheduler shuffles them), so
        # each test decides which row follows which
        patch.object(pd.DataFrame, "sample", lambda df, **kw: df),
        patch.dict(
            os.environ,
            {
                "EVAL_OUTPUT_DIR": str(tmp_path),
                "HF_HOME": str(tmp_path / "hf_home"),
                "GPUS_PER_NODE": "1",
                # the array is sized from QUEUE_LIMIT: 1 runs every row in one task
                "QUEUE_LIMIT": "1",
            },
        ),
    ):
        schedule_evals(
            eval_csv_path=str(jobs),
            skip_checks=True,
            venv_path=str(venv),
            dry_run=True,
            gen_kwargs=gen_kwargs,
        )
    script = next(iter(tmp_path.glob("**/submit_evals.sbatch")))
    log = tmp_path / "launch.log"
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OPENAI_API_KEY", "LMMS_MODEL_ARGS")
    }
    result = subprocess.run(
        ["bash", str(script)],
        env={
            **base,
            "PATH": f"{tools}:{base['PATH']}",
            "SLURM_ARRAY_TASK_ID": "0",
            "SLURM_ARRAY_JOB_ID": "1",
            "SLURM_JOB_ID": "1",
            "LAUNCH_LOG": str(log),
            **env,
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [line.split("\t") for line in log.read_text().splitlines()]
    assert len(calls) == len(rows)
    return calls


QWEN = "Qwen/Qwen3.5-2B"
LLAVA = "llava-hf/llava-interleave-qwen-0.5b-hf"
QWEN_AUDIO = "Qwen/Qwen2-Audio-7B-Instruct"
WHISPER = "openai/whisper-large-v3"


def test_qwen3_classes_answer_without_thinking(tmp_path):
    calls = _run(
        tmp_path,
        [
            (QWEN, "docvqa_val", "qwen3_vl"),
            (LLAVA, "realworldqa", "llava_hf"),
            (QWEN, "chartqa", "qwen3_5"),
            (QWEN, "chartqa", "qwen3_6"),
        ],
        env={},
    )
    assert [(cls, args) for cls, args, _, _ in calls] == [
        ("qwen3_vl", f"pretrained={QWEN},device_map=auto,enable_thinking=False"),
        # other classes refuse the argument, and the previous row's is undone
        ("llava_hf", f"pretrained={LLAVA},device_map=auto"),
        ("qwen3_5", f"pretrained={QWEN},device_map=auto,enable_thinking=False"),
        ("qwen3_6", f"pretrained={QWEN},device_map=auto,enable_thinking=False"),
    ]


def test_a_local_mac_run_keeps_mps(tmp_path):
    calls = _run(
        tmp_path,
        [(QWEN, "docvqa_val", "qwen3_vl"), (LLAVA, "realworldqa", "llava_hf")],
        env={},
        system="Darwin",
    )
    assert [args for _, args, _, _ in calls] == [
        f"pretrained={QWEN},device=mps,device_map=mps,enable_thinking=False",
        f"pretrained={LLAVA},device=mps,device_map=mps",
    ]


@pytest.mark.parametrize(
    "user_args, qwen_args, llava_args",
    [
        ("enable_thinking=True", "enable_thinking=True", "enable_thinking=True"),
        ("dtype=bfloat16", "dtype=bfloat16,enable_thinking=False", "dtype=bfloat16"),
    ],
    ids=["thinking-asked-for", "other-settings"],
)
def test_lmms_model_args_still_decide(tmp_path, user_args, qwen_args, llava_args):
    calls = _run(
        tmp_path,
        [(QWEN, "docvqa_val", "qwen3_vl"), (LLAVA, "realworldqa", "llava_hf")],
        env={"LMMS_MODEL_ARGS": user_args},
    )
    assert [args for _, args, _, _ in calls] == [
        f"pretrained={QWEN},device_map=auto,{qwen_args}",
        f"pretrained={LLAVA},device_map=auto,{llava_args}",
    ]


def test_tasks_that_load_an_unused_judge_get_a_placeholder_key(tmp_path):
    calls = _run(
        tmp_path,
        [
            (QWEN_AUDIO, "wenet_speech_test_meeting", "qwen2_audio"),
            (QWEN_AUDIO, "librispeech_test_clean", "qwen2_audio"),
            (QWEN_AUDIO, "wenet_speech_test_net", "qwen2_audio"),
            (QWEN_AUDIO, "voicebench_openbookqa", "qwen2_audio"),
            (QWEN_AUDIO, "voicebench_advbench", "qwen2_audio"),
            (QWEN_AUDIO, "voicebench_mmsu_law", "qwen2_audio"),
            (LLAVA, "mathvista_testmini_cot", "llava_hf"),
        ],
        env={},
    )
    assert [(task, key) for _, _, task, key in calls] == [
        ("wenet_speech_test_meeting", "unused-placeholder"),
        ("librispeech_test_clean", "<unset>"),  # removed again after the row
        ("wenet_speech_test_net", "unused-placeholder"),
        ("voicebench_openbookqa", "unused-placeholder"),
        ("voicebench_advbench", "unused-placeholder"),
        ("voicebench_mmsu_law", "unused-placeholder"),
        # its GPT fallback would call the API with the placeholder
        ("mathvista_testmini_cot", "<unset>"),
    ]


@pytest.mark.parametrize(
    "user_settings, open_asr, other",
    [
        (None, "max_new_tokens=440", "<unset>"),
        ("num_beams=5", "max_new_tokens=440,num_beams=5", "num_beams=5"),
        # lmms-eval takes the last value of a key
        (
            "max_new_tokens=200",
            "max_new_tokens=440,max_new_tokens=200",
            "max_new_tokens=200",
        ),
    ],
    ids=["no-settings", "beam-search", "own-limit"],
)
def test_whisper_gets_a_token_limit_it_can_take(tmp_path, user_settings, open_asr, other):
    _run(
        tmp_path,
        [
            (WHISPER, "open_asr_earnings22", "whisper"),
            (WHISPER, "librispeech_test_clean", "whisper"),
            (WHISPER, "voxpopuli_en", "whisper"),
            (QWEN_AUDIO, "open_asr_earnings22", "qwen2_audio"),
        ],
        env={},
        gen_kwargs=user_settings,
    )
    log = (tmp_path / "launch.log.gen_kwargs").read_text().splitlines()
    assert [line.split("\t") for line in log] == [
        ["open_asr_earnings22", open_asr],
        ["librispeech_test_clean", other],  # its own limit is low enough
        ["voxpopuli_en", open_asr],
        ["open_asr_earnings22", other],  # only Whisper has the limit
    ]


def test_a_real_key_is_never_replaced(tmp_path):
    calls = _run(
        tmp_path,
        [
            (QWEN_AUDIO, "wenet_speech_test_net", "qwen2_audio"),
            (LLAVA, "realworldqa", "llava_hf"),
        ],
        env={"OPENAI_API_KEY": "sk-real"},
    )
    assert [key for _, _, _, key in calls] == ["sk-real", "sk-real"]
