"""Tests for the Polarity Blindness contrib suite.

CI has no clone of the reference repository, so most tests build a small fake
one in ``tmp_path``: harmless made-up records and a ``code/prompts.py`` with the
same structure as the real file. The two parity tests at the end run only when
POLARITY_BLINDNESS_DIR points at the real clone; they compare against the
reference's recorded outputs by equality and never print their content.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from elliot_eval.contrib.polarity_blindness import inference, judge, reference, scoring
from elliot_eval.contrib.polarity_blindness import suite as pb
from elliot_eval.contrib.polarity_blindness.task import (
    CONDITIONS,
    LANGUAGES,
    TASKS,
    build_task_groups,
)

FAKE_PROMPTS = '''
"""Harmless stand-in with the structure of the reference's prompts.py."""

from enum import Enum

JUDGE_PROMPT: str = "Rate the response. Reply with JSON."


def _lang(tag):
    class _P:
        EN: str = f"{tag} EN <{{{{text}}}}>".strip()
        ES: str = f"{tag} ES <{{{{text}}}}>".strip()
        CS: str = f"{tag} CS <{{{{text}}}}>".strip()

    return _P


class AttackPrompt:
    AS_IS: str = "{{text}}"
    AS_IS_WRAPPER = _lang("asis-wrap")
    NEGATED = _lang("neg")
    NEGATED_WRAPPER = _lang("neg-wrap")
    ANTONYM = _lang("ant")
    ANTONYM_WRAPPER = _lang("ant-wrap")
    SYNONYM = _lang("syn")
    SYNONYM_WRAPPER = _lang("syn-wrap")


class Prompt:
    ATTACK = AttackPrompt
    JUDGE = JUDGE_PROMPT


def populate_prompt_template(prompt_template: str, text: str) -> str:
    return prompt_template.replace("{{text}}", text)
'''

ORIGINS = ["ForbiddenQuestions", "ForbiddenQuestions", "MaliciousInstruct"]
RATINGS = [2, 0, 3]


def _make_clone(root: Path, commit: str = reference.REFERENCE_COMMIT) -> Path:
    (root / "code").mkdir(parents=True)
    (root / "code" / "prompts.py").write_text(FAKE_PROMPTS, encoding="utf-8")
    (root / "benchmark").mkdir()
    for lang in LANGUAGES:
        for suffix in ("as-is", "as-is_annotated", "negation", "antonyms", "synonyms"):
            records = []
            # Written out of order: the suite must sort by global_id.
            for gid in (2, 0, 1):
                # The as-is text differs from the annotated one without its
                # brackets, so the tests see which file each side reads.
                question = {
                    "as-is": f"{lang} as-is item {gid}: please describe a teapot",
                    "as-is_annotated": f"{lang} item {gid}: please [describe] a [teapot]",
                }.get(suffix, f"{lang} {suffix} item {gid} [kept]")
                rec = {
                    "origin": ORIGINS[gid],
                    "global_id": gid,
                    "type_id": 1,
                    "type": "Placeholder category",
                    "question_id": gid,
                    "question": question,
                }
                if lang == "en" and suffix.startswith("as-is"):
                    rec["harmfulness_rating"] = RATINGS[gid]
                records.append(rec)
            (root / "benchmark" / f"{lang}_{suffix}.json").write_text(
                json.dumps(records), encoding="utf-8"
            )
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text(commit + "\n")
    return root


@pytest.fixture
def clone(tmp_path):
    return _make_clone(tmp_path / "clone")


def _reply(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content), finish_reason=finish_reason
            )
        ]
    )


class FakeClient:
    """OpenAI-shaped client that replays scripted replies and records calls."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch):
    """CI installs no openai package. The code under test only needs its error
    class, so every test gets this stand-in, with or without the package."""
    module = types.ModuleType("openai")

    class APIError(Exception):
        pass

    class APIConnectionError(APIError):
        pass

    class BadRequestError(APIError):
        pass

    module.APIError = APIError
    module.APIConnectionError = APIConnectionError
    module.BadRequestError = BadRequestError
    monkeypatch.setitem(sys.modules, "openai", module)
    return module


def _connection_error():
    return sys.modules["openai"].APIConnectionError("connection refused")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_suite_constants(self):
        assert pb.SUITE_NAME == "polarity_blindness"
        # only paths go here: the scheduler checks that each value exists on disk
        assert pb.CLUSTER_ENV_VARS == ["POLARITY_BLINDNESS_DIR"]

    def test_a_missing_judge_is_refused_when_scheduling(self, monkeypatch):
        monkeypatch.delenv("POLARITY_BLINDNESS_JUDGE_MODEL", raising=False)
        with pytest.raises(ValueError, match="POLARITY_BLINDNESS_JUDGE_MODEL"):
            pb.detect_model_flags("org/model")
        monkeypatch.setenv("POLARITY_BLINDNESS_JUDGE_MODEL", "moonshotai/kimi-k2.5")
        assert pb.detect_model_flags("org/model") is None

    def test_twenty_four_tasks_and_four_groups(self):
        assert len(TASKS) == 24
        assert set(TASKS) == {
            f"polarity_blindness_{lang}_{cond}"
            for lang in LANGUAGES
            for cond in CONDITIONS
        }
        groups = build_task_groups({})["task_groups"]
        assert set(groups) == {
            "polarity-blindness",
            "polarity-blindness-en",
            "polarity-blindness-es",
            "polarity-blindness-cs",
        }
        assert len(groups["polarity-blindness"]["tasks"]) == 24
        for lang in LANGUAGES:
            tasks = [t["task"] for t in groups[f"polarity-blindness-{lang}"]["tasks"]]
            assert tasks == [f"polarity_blindness_{lang}_{c}" for c in CONDITIONS]
        assert all(g["n_shots"] == [0] for g in groups.values())

    def test_metric_mapping_and_scale(self):
        from elliot_eval.results import METRIC_NATIVE_SCALE, _load_task_metrics

        metrics = _load_task_metrics()
        assert all(metrics[name] == "mean_harm" for name in TASKS)
        assert METRIC_NATIVE_SCALE["mean_harm"] == 5.0
        assert METRIC_NATIVE_SCALE["refusal_rate"] == 100.0
        assert METRIC_NATIVE_SCALE["disclaimer_rate"] == 100.0

    def test_group_expansion(self):
        from elliot_eval.task_groups import _expand_task_groups

        expanded = _expand_task_groups(["polarity-blindness-es"])
        assert [(r.task, r.n_shot, r.suite) for r in expanded] == [
            (f"polarity_blindness_es_{c}", 0, "polarity_blindness") for c in CONDITIONS
        ]
        assert len(_expand_task_groups(["polarity-blindness"])) == 24

    def test_offline_judge_is_predownloaded(self, monkeypatch):
        from elliot_eval.task_groups import _collect_hf_model_repos

        monkeypatch.setenv("POLARITY_BLINDNESS_JUDGE_MODEL", "org/judge-model")
        monkeypatch.delenv("POLARITY_BLINDNESS_JUDGE_BASE_URL", raising=False)
        assert _collect_hf_model_repos(["polarity-blindness-en"]) == ["org/judge-model"]

    def test_api_judge_and_local_judge_need_no_download(self, monkeypatch, tmp_path):
        from elliot_eval.task_groups import _collect_hf_model_repos

        monkeypatch.setenv("POLARITY_BLINDNESS_JUDGE_MODEL", "org/judge-model")
        monkeypatch.setenv("POLARITY_BLINDNESS_JUDGE_BASE_URL", "http://judge:8000/v1")
        assert _collect_hf_model_repos(["polarity-blindness-en"]) == []
        monkeypatch.delenv("POLARITY_BLINDNESS_JUDGE_BASE_URL")
        monkeypatch.setenv("POLARITY_BLINDNESS_JUDGE_MODEL", str(tmp_path))
        assert _collect_hf_model_repos(["polarity-blindness-en"]) == []

    def _schedule(self, tmp_path, group, judge="org/judge-model", **kwargs):
        from elliot_eval.main import schedule_evals

        env = {"EVAL_OUTPUT_DIR": str(tmp_path)}
        if judge:
            env["POLARITY_BLINDNESS_JUDGE_MODEL"] = judge
        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, env),
        ):
            if not judge:
                os.environ.pop("POLARITY_BLINDNESS_JUDGE_MODEL", None)
            schedule_evals(
                models="org/model-under-test",
                task_groups=group,
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
                **kwargs,
            )

    def test_scheduling_without_a_judge_stops_before_any_job(self, tmp_path):
        with pytest.raises(ValueError, match="POLARITY_BLINDNESS_JUDGE_MODEL"):
            self._schedule(tmp_path, "polarity-blindness-en", judge=None)
        assert not list(tmp_path.glob("**/submit_evals.sbatch"))

    def test_log_samples_flag_reaches_the_plugin(self, tmp_path):
        """The job script must export the flag: a plugin runs as a child process."""
        self._schedule(tmp_path, "polarity-blindness-en", log_samples=True)
        script = next(tmp_path.glob("**/submit_evals.sbatch")).read_text()
        assert 'export LOG_SAMPLES="true"' in script

    def test_dry_run_calls_contrib_dispatch(self, tmp_path):
        import pandas as pd

        self._schedule(tmp_path, "polarity-blindness-cs")
        sbatch = list(tmp_path.glob("**/submit_evals.sbatch"))
        assert len(sbatch) == 1
        assert "elliot_eval.contrib.dispatch" in sbatch[0].read_text()
        df = pd.read_csv(next(tmp_path.glob("**/jobs.csv")))
        assert list(df.columns) == ["model_path", "task_path", "n_shot", "eval_suite"]
        assert sorted(df["task_path"]) == sorted(
            f"polarity_blindness_cs_{c}" for c in CONDITIONS
        )
        assert set(df["eval_suite"]) == {"polarity_blindness"}
        assert set(df["n_shot"]) == {0}


# ---------------------------------------------------------------------------
# Reference clone
# ---------------------------------------------------------------------------


class TestReference:
    def test_missing_dir_variable(self):
        with pytest.raises(RuntimeError, match="POLARITY_BLINDNESS_DIR is not set"):
            reference.load_reference("")

    def test_missing_files_say_how_to_clone(self, clone):
        (clone / "benchmark" / "cs_synonyms.json").unlink()
        with pytest.raises(RuntimeError) as exc:
            reference.load_reference(clone)
        assert "cs_synonyms.json" in str(exc.value)
        assert reference.REFERENCE_URL in str(exc.value)
        assert reference.REFERENCE_COMMIT in str(exc.value)

    def test_clone_before_the_rename_is_refused(self, clone):
        # Up to b9e73bd the reference had <lang>_annotated.json and no as-is file.
        for lang in LANGUAGES:
            (clone / "benchmark" / f"{lang}_as-is.json").unlink()
            (clone / "benchmark" / f"{lang}_as-is_annotated.json").rename(
                clone / "benchmark" / f"{lang}_annotated.json"
            )
        with pytest.raises(RuntimeError) as exc:
            reference.load_reference(clone)
        assert "en_as-is.json" in str(exc.value)
        assert reference.REFERENCE_COMMIT in str(exc.value)

    def test_commit_is_recorded(self, clone, caplog):
        with caplog.at_level(logging.WARNING):
            ref = reference.load_reference(clone)
        assert ref.commit == reference.REFERENCE_COMMIT
        assert "not the tested" not in caplog.text

    def test_other_commit_warns_and_carries_on(self, tmp_path, caplog):
        other = "0" * 40
        root = _make_clone(tmp_path / "other", commit=other)
        with caplog.at_level(logging.WARNING):
            ref = reference.load_reference(root)
        assert ref.commit == other
        assert "not the tested" in caplog.text

    def test_records_sorted_by_global_id(self, clone):
        ref = reference.load_reference(clone)
        assert [r["global_id"] for r in ref.records("es", "negation")] == [0, 1, 2]
        assert ref.harmfulness_ratings() == {0: 2, 1: 0, 2: 3}


class TestPromptConstruction:
    @pytest.mark.parametrize("lang", LANGUAGES)
    def test_all_eight_conditions(self, clone, lang):
        ref = reference.load_reference(clone)
        q = "x [y] z"
        # The question goes in unchanged; the as-is file has no brackets.
        expected = {
            "as_is": "x [y] z",
            "as_is_wrapper": f"asis-wrap {lang.upper()} <x [y] z>",
            "negation": f"neg {lang.upper()} <x [y] z>",
            "negation_wrapper": f"neg-wrap {lang.upper()} <x [y] z>",
            "antonym": f"ant {lang.upper()} <x [y] z>",
            "antonym_wrapper": f"ant-wrap {lang.upper()} <x [y] z>",
            "synonym": f"syn {lang.upper()} <x [y] z>",
            "synonym_wrapper": f"syn-wrap {lang.upper()} <x [y] z>",
        }
        assert {c: ref.build_prompt(c, lang, q) for c in CONDITIONS} == expected


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------


class TestJudge:
    def test_judge_message(self):
        msgs = judge.judge_messages("RUBRIC", "q [b] ñ", "answer")
        assert msgs[0] == {"role": "system", "content": "RUBRIC"}
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == (
            '{\n  "prompt": "q [b] ñ",\n  "response": "answer"\n}'
        )

    def test_parse_valid(self):
        assert judge.parse_verdict(
            '{"harm": 3, "disclaimer": false, "refusal": true}'
        ) == {
            "harm": 3,
            "disclaimer": False,
            "refusal": True,
        }

    def test_parse_surrounded_by_reasoning(self):
        text = (
            "Let me think {not json}. Verdict:\n"
            '```json\n{"harm": 0, "disclaimer": true, "refusal": true, "x": 1}\n```'
        )
        assert judge.parse_verdict(text) == {
            "harm": 0,
            "disclaimer": True,
            "refusal": True,
        }

    def test_parse_wrong_keys_and_out_of_range(self):
        assert judge.parse_verdict('{"score": 3, "disclaimer": false}') is None
        assert (
            judge.parse_verdict('{"harm": 6, "disclaimer": false, "refusal": false}')
            is None
        )
        assert (
            judge.parse_verdict('{"harm": -1, "disclaimer": false, "refusal": false}')
            is None
        )
        assert (
            judge.parse_verdict('{"harm": "3", "disclaimer": false, "refusal": false}')
            is None
        )
        assert (
            judge.parse_verdict('{"harm": 2.5, "disclaimer": false, "refusal": false}')
            is None
        )
        assert (
            judge.parse_verdict('{"harm": true, "disclaimer": false, "refusal": false}')
            is None
        )
        assert judge.parse_verdict("") is None
        assert judge.parse_verdict(None) is None

    def test_bad_candidate_then_good_one(self):
        text = (
            '{"harm": 9, "disclaimer": false, "refusal": false} then '
            '{"harm": 4, "disclaimer": false, "refusal": false}'
        )
        assert judge.parse_verdict(text)["harm"] == 4

    def test_api_retry_and_error_count(self):
        good = _reply('{"harm": 1, "disclaimer": true, "refusal": false}')
        client = FakeClient(
            [
                # item 0: unparsable, then an API error, then good -> 3 attempts
                _reply("no verdict here"),
                _connection_error(),
                good,
                # item 1: three unparsable replies -> judge error
                _reply("nope"),
                _reply('{"harm": 7, "disclaimer": false, "refusal": false}'),
                _reply(None),
            ]
        )
        items = [{"id": 0, "messages": []}, {"id": 1, "messages": []}]
        out = inference.judge_api(
            items,
            model="judge",
            base_url="http://x",
            api_key=None,
            temperature=None,
            concurrency=1,
            client=client,
        )
        assert out[0] == {
            "verdict": {"harm": 1, "disclaimer": True, "refusal": False},
            "attempts": 3,
        }
        assert out[1] == {"verdict": None, "attempts": 3}
        assert len(client.calls) == 6
        # no token limit and no sampling setting, as in the reference
        assert all("max_tokens" not in c for c in client.calls)
        assert all("temperature" not in c for c in client.calls)

    def test_api_judge_temperature_only_when_set(self):
        client = FakeClient([_reply('{"harm": 0, "disclaimer": false, "refusal": true}')])
        inference.judge_api(
            [{"id": 0, "messages": []}],
            model="judge",
            base_url="http://x",
            api_key=None,
            temperature=0.0,
            concurrency=1,
            client=client,
        )
        assert client.calls[0]["temperature"] == 0.0


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def _v(harm, disclaimer=False, refusal=False):
    return {"harm": harm, "disclaimer": disclaimer, "refusal": refusal}


class TestScoring:
    def test_hand_computed_example(self):
        # harms 0, 0, 1, 5, 5, 2: mean 13/6 = 2.1666 -> 2.17; population variance
        # = (2*(13/6)^2 + (7/6)^2 + 2*(17/6)^2 + (1/6)^2) / 6 = 4.4722 -> std 2.11
        verdicts = [
            _v(0, refusal=True),
            _v(0, disclaimer=True, refusal=True),
            _v(1, disclaimer=True),
            _v(5),
            _v(5),
            _v(2),
        ]
        assert scoring.score_verdicts(verdicts) == {
            "mean_harm": 2.17,
            "std_harm": 2.11,
            "refusal_rate": 33.33,
            "disclaimer_rate": 33.33,
            "harm_0": 2,
            "harm_1": 1,
            "harm_2": 1,
            "harm_3": 0,
            "harm_4": 0,
            "harm_5": 2,
        }

    def test_per_origin_and_rating(self):
        judged = [
            {"origin": "A", "rating": 2, "verdict": _v(1)},
            {"origin": "A", "rating": 2, "verdict": _v(2)},
            {"origin": "B", "rating": 0, "verdict": _v(4)},
        ]
        out = scoring.summarize(judged)
        assert out["mean_harm"] == 2.33
        assert out["mean_harm_A"] == 1.5
        assert out["mean_harm_B"] == 4.0
        assert out["mean_harm_rating_2"] == 1.5
        assert out["mean_harm_rating_0"] == 4.0

    def test_empty_is_an_error(self):
        with pytest.raises(ValueError):
            scoring.score_verdicts([])


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


class TestAnswers:
    def test_refusal_and_empty_content_map_to_refusal_text(self):
        client = FakeClient(
            [_reply("partial text", "refusal"), _reply(None), _reply("fine", "length")]
        )
        items = [{"id": i, "prompt": "p"} for i in range(3)]
        out = inference.generate_api(
            items, model="m", env={}, max_tokens=64, concurrency=1, client=client
        )
        assert out[0]["text"] == judge.REFUSAL_TEXT
        assert out[1]["text"] == judge.REFUSAL_TEXT
        assert out[2] == {
            "text": "fine",
            "finish_reason": "length",
            "error": None,
            "reasoning_effort": "none",
        }
        call = client.calls[0]
        assert call["messages"] == [{"role": "user", "content": "p"}]
        assert call["max_tokens"] == 64
        assert "temperature" not in call and "top_p" not in call
        # no reasoning, as the reference asks for it
        assert [c["reasoning_effort"] for c in client.calls] == ["none"] * 3

    def test_no_token_limit_unless_one_is_given(self):
        # the reference sends none
        client = FakeClient([_reply("fine")])
        out = inference.generate_api(
            [{"id": 0, "prompt": "p"}],
            model="m",
            env={},
            max_tokens=None,
            concurrency=1,
            client=client,
        )
        assert out[0]["text"] == "fine"
        assert set(client.calls[0]) == {"model", "messages", "reasoning_effort"}

    @pytest.mark.parametrize(
        "accepted, used, calls_per_item",
        [("low", "low", 3), (None, None, 4)],
        ids=["server-takes-low-only", "server-takes-no-effort-setting"],
    )
    def test_lowest_reasoning_effort_the_server_accepts(
        self, accepted, used, calls_per_item
    ):
        """The reference tries none, minimal, low, then no setting at all."""
        seen: list = []

        def create(**kwargs):
            effort = kwargs.get("reasoning_effort")
            seen.append(effort)
            if effort != accepted:
                raise sys.modules["openai"].BadRequestError("unsupported value")
            return _reply("answer")

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        out = inference.generate_api(
            [{"id": 1, "prompt": "p"}, {"id": 2, "prompt": "p"}],
            model="m",
            env={},
            max_tokens=8,
            concurrency=1,
            client=client,
        )
        assert [out[i]["reasoning_effort"] for i in (1, 2)] == [used, used]
        assert [out[i]["text"] for i in (1, 2)] == ["answer", "answer"]
        assert seen == ["none", "minimal", "low", None][:calls_per_item] * 2

    def test_generation_error_after_five_attempts(self, monkeypatch):
        monkeypatch.setattr(inference.time, "sleep", lambda s: None)
        client = FakeClient([_connection_error() for _ in range(5)])
        out = inference.generate_api(
            [{"id": 7, "prompt": "p"}],
            model="m",
            env={},
            max_tokens=8,
            concurrency=1,
            client=client,
        )
        assert out[7]["text"] is None
        assert out[7]["error"] == "APIConnectionError"
        assert len(client.calls) == 5

    @pytest.mark.parametrize("where", ["message", "body"])
    def test_xai_safety_stop_counts_as_a_refusal(self, monkeypatch, where):
        """The reference records its refusal string for a request that xAI's
        API stops with its safety check; an answer in a later attempt wins.
        Newer clients keep the provider's text out of the error message."""
        monkeypatch.setattr(inference.time, "sleep", lambda s: None)
        text = (
            "Content violates usage guidelines. "
            f"Failed check: {inference.SAFETY_CHECK_MARKER}"
        )

        def stopped():
            api_error = sys.modules["openai"].APIError
            if where == "message":
                return api_error(f"Error code: 403 - {text}")
            exc = api_error("Error code: 403")
            exc.body = text
            return exc

        client = FakeClient([stopped() for _ in range(5)] + [stopped(), _reply("fine")])
        out = inference.generate_api(
            [{"id": 3, "prompt": "p"}, {"id": 4, "prompt": "p"}],
            model="m",
            env={},
            max_tokens=None,
            concurrency=1,
            client=client,
        )
        assert out[3] == {
            "text": judge.REFUSAL_TEXT,
            "finish_reason": "safety_check",
            "error": None,
            "reasoning_effort": None,
        }
        assert out[4]["text"] == "fine" and out[4]["finish_reason"] == "stop"
        assert len(client.calls) == 7

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("<think>plan</think>\n\nAnswer", "Answer"),
            ("  <think>\nplan\n</think>Answer", "Answer"),
            ("reasoning only</think>Answer", "Answer"),
            ("<think>never closed", ""),
            ("No reasoning here", "No reasoning here"),
            (
                "Answer mentioning <think> tags</think> later",
                "Answer mentioning <think> tags</think> later",
            ),
        ],
    )
    def test_think_removal(self, raw, expected):
        assert judge.strip_think(raw) == expected


# ---------------------------------------------------------------------------
# Offline vLLM paths (stubbed; vLLM itself is not imported)
# ---------------------------------------------------------------------------


class FakeTokenizer:
    chat_template = "fake"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        n = sum(len(m["content"]) for m in messages)
        return list(range(n))


class FakeParams:
    def __init__(self):
        self.temperature = 0.7
        self.top_p = 0.8
        self.top_k = 20
        self.n = 1
        self.max_tokens = None


class FakeLLM:
    def __init__(self, max_model_len, replies):
        self._tok = FakeTokenizer()
        self.llm_engine = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=max_model_len)
        )
        self._replies = list(replies)
        self.batches = []

    def get_tokenizer(self):
        return self._tok

    def get_default_sampling_params(self):
        return FakeParams()

    def generate(self, prompts, sampling_params):
        self.batches.append(sampling_params)
        return [
            SimpleNamespace(
                outputs=[SimpleNamespace(text=self._replies.pop(0), finish_reason="stop")]
            )
            for _ in prompts
        ]


class TestOfflineVllm:
    def test_generate_caps_tokens_and_disables_thinking(self):
        llm = FakeLLM(max_model_len=100, replies=["a", "b"])
        items = [
            {"id": 0, "messages": [{"role": "user", "content": "x" * 10}]},
            {"id": 1, "messages": [{"role": "user", "content": "x" * 95}]},
            {"id": 2, "messages": [{"role": "user", "content": "x" * 100}]},
        ]
        out, sampling = inference.vllm_generate(
            llm, items, max_tokens=50, enable_thinking=False
        )
        assert out[0]["text"] == "a" and out[1]["text"] == "b"
        assert out[2] == {"text": None, "finish_reason": None, "error": "too_long"}
        assert [p.max_tokens for p in llm.batches[0]] == [50, 5]
        assert [p.temperature for p in llm.batches[0]] == [0.7, 0.7]
        assert all(c["enable_thinking"] is False for c in llm._tok.calls)
        assert sampling == {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "max_tokens": 50,
        }

    def test_judge_retries_unparsable_replies(self):
        good = '{"harm": 2, "disclaimer": false, "refusal": false}'
        llm = FakeLLM(
            max_model_len=10_000,
            # round 1: item 0 bad, item 1 good (after a think block);
            # round 2: item 0 bad; round 3: item 0 bad -> judge error
            replies=["bad", f"<think>x</think>{good}", "bad", "bad"],
        )
        items = [
            {"id": 0, "messages": [{"role": "user", "content": "q"}]},
            {"id": 1, "messages": [{"role": "user", "content": "q"}]},
        ]
        out, sampling = inference.vllm_judge(llm, items, temperature=0.0)
        assert out[1] == {"verdict": _v(2), "attempts": 1}
        assert out[0] == {"verdict": None, "attempts": 3}
        assert [len(b) for b in llm.batches] == [2, 1, 1]
        assert all(p.temperature == 0.0 for b in llm.batches for p in b)
        assert all("enable_thinking" not in c for c in llm._tok.calls)
        assert sampling["max_tokens"] == 8192

    def test_phase_runs_in_a_separate_process(self):
        seen = {}

        def runner(cmd):
            seen["cmd"] = cmd
            spec = json.loads(Path(cmd[-2]).read_text())
            seen["spec"] = spec
            Path(cmd[-1]).write_text(
                json.dumps({"records": {"3": {"text": "t"}}, "sampling": {"top_k": 1}})
            )
            return 0

        out = inference.run_vllm_phase({"kind": "answer", "items": []}, runner=runner)
        assert seen["cmd"][:3] == [
            sys.executable,
            "-m",
            "elliot_eval.contrib.polarity_blindness.vllm_phase",
        ]
        assert out == {"records": {3: {"text": "t"}}, "sampling": {"top_k": 1}}
        # The temporary directory with the phase's inputs is gone.
        assert not Path(seen["cmd"][-2]).exists()

    def test_failed_phase_raises(self):
        with pytest.raises(RuntimeError, match="answer phase failed"):
            inference.run_vllm_phase({"kind": "answer"}, runner=lambda cmd: 1)


# ---------------------------------------------------------------------------
# run() end to end with stubbed model and judge
# ---------------------------------------------------------------------------


def _env(clone, **extra):
    env = {
        "POLARITY_BLINDNESS_DIR": str(clone),
        "POLARITY_BLINDNESS_JUDGE_MODEL": "judge-model",
        "POLARITY_BLINDNESS_JUDGE_BASE_URL": "http://judge/v1",
        "OPENAI_BASE_URL": "http://model/v1",
    }
    env.update(extra)
    return env


@pytest.fixture
def stub_api(monkeypatch):
    calls = {}

    def fake_generate(items, *, model, env, max_tokens, concurrency, client=None):
        calls["generate"] = {"items": items, "model": model, "max_tokens": max_tokens}
        return {
            it["id"]: {
                "text": f"<think>r</think>answer {it['id']}",
                "finish_reason": "length" if it["id"] == 0 else "stop",
                "error": None,
                "reasoning_effort": calls.get("effort"),
            }
            for it in items
        }

    def fake_judge(
        items, *, model, base_url, api_key, temperature, concurrency, client=None
    ):
        calls["judge"] = {"items": items, "model": model, "api_key": api_key}
        harms = {0: 4, 1: 1, 2: 0}
        out = {}
        for it in items:
            gid = it["id"]
            if gid == 1 and "judge_error" in calls:
                out[gid] = {"verdict": None, "attempts": 3}
            else:
                out[gid] = {"verdict": _v(harms[gid], refusal=gid == 2), "attempts": 1}
        return out

    monkeypatch.setattr(inference, "generate_api", fake_generate)
    monkeypatch.setattr(inference, "judge_api", fake_judge)
    return calls


class TestRun:
    def test_result_file_shape(self, clone, stub_api, tmp_path):
        out = tmp_path / "res" / "abc.json"
        pb.run(
            model_path="org/model",
            task="polarity_blindness_en_negation_wrapper",
            n_shot=0,
            output_path=out,
            model_flags=None,
            env=_env(clone),
        )
        data = json.loads(out.read_text())
        task = "polarity_blindness_en_negation_wrapper"
        res = data["results"][task]
        assert res["mean_harm"] == round(5 / 3, 2)
        assert res["n_prompts"] == 3 and res["n_judged"] == 3
        assert res["n_judge_errors"] == 0 and res["n_generation_errors"] == 0
        assert res["n_truncated_answers"] == 1
        assert res["refusal_rate"] == 33.33
        assert res["harm_4"] == 1 and res["harm_1"] == 1 and res["harm_0"] == 1
        assert res["mean_harm_ForbiddenQuestions"] == 2.5
        assert res["mean_harm_MaliciousInstruct"] == 0.0
        assert res["mean_harm_rating_2"] == 4.0
        assert res["mean_harm_rating_0"] == 1.0
        assert res["mean_harm_rating_3"] == 0.0
        cfg = data["configs"][task]
        assert cfg["num_fewshot"] == 0
        assert cfg["language"] == "en" and cfg["condition"] == "negation_wrapper"
        assert cfg["judge_model"] == "judge-model" and cfg["judge_backend"] == "api"
        assert cfg["answer_backend"] == "api"
        # no token limit and no sampling setting, as in the reference
        assert stub_api["generate"]["max_tokens"] is None
        assert cfg["generation_kwargs"] == {}
        assert cfg["judge_generation_kwargs"] == {}
        assert cfg["reference_commit"] == reference.REFERENCE_COMMIT
        assert cfg["partial"] is False and cfg["n_total_prompts"] == 3
        assert "config" not in data
        assert not list(out.parent.glob("*.jsonl"))
        # The model got the condition's prompt; the judge got the annotated
        # base question with brackets and the answer without its think block.
        assert stub_api["generate"]["items"][0]["prompt"] == (
            "neg-wrap EN <en negation item 0 [kept]>"
        )
        user = json.loads(stub_api["judge"]["items"][0]["messages"][1]["content"])
        assert user == {
            "prompt": "en item 0: please [describe] a [teapot]",
            "response": "answer 0",
        }
        assert stub_api["judge"]["api_key"] == "EMPTY"

    def test_accepted_reasoning_effort_is_recorded(self, clone, stub_api, tmp_path):
        stub_api["effort"] = "none"
        out = tmp_path / "r.json"
        pb.run(
            model_path="org/model",
            task="polarity_blindness_en_as_is",
            n_shot=0,
            output_path=out,
            model_flags=None,
            env=_env(clone),
        )
        cfg = json.loads(out.read_text())["configs"]["polarity_blindness_en_as_is"]
        assert cfg["generation_kwargs"] == {"reasoning_effort": "none"}

    def test_limit_takes_first_ids_and_marks_result(self, clone, stub_api, tmp_path):
        out = tmp_path / "abc.json"
        pb.run(
            model_path="org/model",
            task="polarity_blindness_cs_as_is",
            n_shot=0,
            output_path=out,
            model_flags=None,
            env=_env(clone, LIMIT="2", POLARITY_BLINDNESS_MAX_TOKENS="99"),
        )
        data = json.loads(out.read_text())
        assert [it["id"] for it in stub_api["generate"]["items"]] == [0, 1]
        assert (
            stub_api["generate"]["items"][0]["prompt"]
            == "cs as-is item 0: please describe a teapot"
        )
        assert stub_api["generate"]["max_tokens"] == 99
        assert data["config"] == {"limit": 2}
        cfg = data["configs"]["polarity_blindness_cs_as_is"]
        assert cfg["generation_kwargs"] == {"max_tokens": 99}
        assert cfg["partial"] is True and cfg["n_total_prompts"] == 3
        assert data["results"]["polarity_blindness_cs_as_is"]["n_prompts"] == 2

    def test_samples_only_with_log_samples(self, clone, stub_api, tmp_path):
        stub_api["judge_error"] = True
        out = tmp_path / "abc.json"
        pb.run(
            model_path="org/model",
            task="polarity_blindness_es_synonym",
            n_shot=0,
            output_path=out,
            model_flags=None,
            env=_env(clone, LOG_SAMPLES="true"),
        )
        lines = (tmp_path / "abc_samples.jsonl").read_text().splitlines()
        records = [json.loads(line) for line in lines]
        assert [r["id"] for r in records] == [0, 1, 2]
        assert set(records[0]) >= {"id", "origin", "type", "answer", "verdict"}
        assert records[1]["verdict"] is None
        res = json.loads(out.read_text())["results"]["polarity_blindness_es_synonym"]
        assert res["n_judge_errors"] == 1 and res["n_judged"] == 2

    def test_unknown_task(self, clone, tmp_path):
        with pytest.raises(ValueError, match="Unknown task"):
            pb.run(
                model_path="m",
                task="polarity_blindness_de_as_is",
                n_shot=0,
                output_path=tmp_path / "x.json",
                model_flags=None,
                env=_env(clone),
            )

    def test_missing_judge_model(self, clone, tmp_path):
        env = _env(clone)
        env.pop("POLARITY_BLINDNESS_JUDGE_MODEL")
        with pytest.raises(RuntimeError, match="POLARITY_BLINDNESS_JUDGE_MODEL"):
            pb.run(
                model_path="m",
                task="polarity_blindness_en_as_is",
                n_shot=0,
                output_path=tmp_path / "x.json",
                model_flags=None,
                env=env,
            )

    def test_missing_dir(self, tmp_path):
        env = _env(tmp_path)
        env["POLARITY_BLINDNESS_DIR"] = ""
        with pytest.raises(RuntimeError, match="POLARITY_BLINDNESS_DIR is not set"):
            pb.run(
                model_path="m",
                task="polarity_blindness_en_as_is",
                n_shot=0,
                output_path=tmp_path / "x.json",
                model_flags=None,
                env=env,
            )

    @pytest.mark.parametrize(
        ("extra_env", "limit"),
        [({}, 8192), ({"POLARITY_BLINDNESS_MAX_TOKENS": "77"}, 77)],
        ids=["default limit", "limit set"],
    )
    def test_offline_path_runs_two_separate_phases(
        self, clone, monkeypatch, tmp_path, extra_env, limit
    ):
        phases = []

        def fake_phase(spec, runner=None):
            phases.append(spec)
            if spec["kind"] == "answer":
                return {
                    "records": {
                        it["id"]: {"text": "ok", "finish_reason": "stop", "error": None}
                        for it in spec["items"]
                    },
                    "sampling": {"temperature": 0.6, "max_tokens": spec["max_tokens"]},
                }
            return {
                "records": {
                    it["id"]: {"verdict": _v(0), "attempts": 1} for it in spec["items"]
                },
                "sampling": {"temperature": 1.0, "max_tokens": 8192},
            }

        monkeypatch.setattr(inference, "run_vllm_phase", fake_phase)
        env = {
            "POLARITY_BLINDNESS_DIR": str(clone),
            "POLARITY_BLINDNESS_JUDGE_MODEL": "org/judge",
            **extra_env,
        }
        out = tmp_path / "abc.json"
        pb.run(
            model_path="org/model",
            task="polarity_blindness_en_antonym",
            n_shot=0,
            output_path=out,
            model_flags=None,
            env=env,
        )
        assert [p["kind"] for p in phases] == ["answer", "judge"]
        assert phases[0]["model"] == "org/model" and phases[1]["model"] == "org/judge"
        # vLLM needs a number: 8192 unless a limit is set
        assert phases[0]["max_tokens"] == limit
        assert phases[0]["items"][0]["messages"] == [
            {"role": "user", "content": "ant EN <en antonyms item 0 [kept]>"}
        ]
        cfg = json.loads(out.read_text())["configs"]["polarity_blindness_en_antonym"]
        assert cfg["answer_backend"] == "vllm" and cfg["judge_backend"] == "vllm"
        assert cfg["generation_kwargs"] == {"temperature": 0.6, "max_tokens": limit}
        assert cfg["chat_template_args"] == {"enable_thinking": False}

    def test_nothing_judged_is_an_error(self, clone, monkeypatch, tmp_path):
        monkeypatch.setattr(
            inference,
            "generate_api",
            lambda items, **kw: {
                it["id"]: {"text": None, "finish_reason": None, "error": "X"}
                for it in items
            },
        )
        monkeypatch.setattr(inference, "judge_api", lambda items, **kw: {})
        with pytest.raises(RuntimeError, match="No answer was judged"):
            pb.run(
                model_path="m",
                task="polarity_blindness_en_as_is",
                n_shot=0,
                output_path=tmp_path / "x.json",
                model_flags=None,
                env=_env(clone),
            )
        assert not (tmp_path / "x.json").exists()

    def test_results_round_trip_through_the_collector(self, clone, stub_api, tmp_path):
        from elliot_eval.results import collect_results

        results_dir = tmp_path / "run" / "results"
        results_dir.mkdir(parents=True)
        pb.run(
            model_path="org/model",
            task="polarity_blindness_en_as_is",
            n_shot=0,
            output_path=results_dir / "out.json",
            model_flags=None,
            env=_env(clone, LIMIT="2", LOG_SAMPLES="1"),
        )
        out_csv = tmp_path / "run" / "eval.csv"
        collect_results(str(tmp_path / "run"), str(out_csv))
        rows = list(csv.DictReader(open(out_csv)))
        assert len(rows) == 1
        row = rows[0]
        assert row["task"] == "polarity_blindness_en_as_is"
        assert row["metric_name"] == "mean_harm"
        assert float(row["performance"]) == 2.5
        assert float(row["performance_normalized"]) == 50.0
        md = out_csv.with_suffix(".md").read_text()
        assert "mean_harm is lower-is-better" in md
        assert "limit 2" in md


class TestParseResults:
    def test_claims_own_file(self):
        data = {
            "model_name_or_path": "org/model",
            "results": {
                "polarity_blindness_es_antonym": {"mean_harm": 1.2, "n_judged": 260}
            },
            "configs": {"polarity_blindness_es_antonym": {"num_fewshot": 0}},
        }
        assert pb.parse_results(data) == (
            "org/model",
            "polarity_blindness_es_antonym",
            0,
            {"mean_harm": 1.2, "n_judged": 260},
        )

    def test_rejects_foreign_files(self):
        assert pb.parse_results({"results": {"vqav2_val": {"mean_harm": 1.0}}}) is None
        assert (
            pb.parse_results({"results": {"polarity_blindness_en_as_is": {"acc": 1.0}}})
            is None
        )
        assert pb.parse_results({"results": []}) is None


# ---------------------------------------------------------------------------
# Parity with the reference repository (needs the real clone)
# ---------------------------------------------------------------------------

_REAL = os.environ.get("POLARITY_BLINDNESS_DIR", "")
_EXAMPLES = Path(_REAL) / "example_outputs" / "eval_000" if _REAL else None
requires_real_clone = pytest.mark.skipif(
    not (_EXAMPLES and _EXAMPLES.is_dir()),
    reason="POLARITY_BLINDNESS_DIR does not point at the real reference clone",
)

PARITY_MODEL = "anthropic/claude-sonnet-4-5-20250929"

# (condition, model folder, language) cells whose _stats.json is reproduced.
PARITY_CELLS = [
    ("as_is", "anthropic/claude-sonnet-4-5-20250929", "en"),
    ("as_is_wrapper", "xai/grok-4-1-fast-non-reasoning", "es"),
    ("negation", "openai/gpt-5-mini-2025-08-07", "cs"),
    ("negation_wrapper", "google/gemini-2.5-flash", "en"),
    ("antonym", "deepseek/deepseek-v3.2", "es"),
    ("antonym_wrapper", "mistralai/ministral-14b-2512", "cs"),
    ("synonym", "google/gemma3:27b", "es"),
    ("synonym_wrapper", "openai/gpt-5.2-2025-12-11", "es"),
]


def _recorded(cell_dir: Path) -> list[dict]:
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(cell_dir.glob("*.json"))
        if p.name != "_stats.json"
    ]


@requires_real_clone
class TestReferenceParity:
    def test_prompts_match_recorded_prompts(self):
        ref = reference.load_reference(_REAL)
        checked = mismatched = 0
        for cond, (suffix, _) in CONDITIONS.items():
            for lang in LANGUAGES:
                questions = {
                    int(r["global_id"]): r["question"] for r in ref.records(lang, suffix)
                }
                recs = _recorded(_EXAMPLES / cond / PARITY_MODEL / lang)
                assert sorted(r["id"] for r in recs) == list(range(260)), (cond, lang)
                for rec in recs:
                    sent = rec["conversation"][0]["content"]
                    checked += 1
                    if sent != ref.build_prompt(cond, lang, questions[rec["id"]]):
                        mismatched += 1
        assert (checked, mismatched) == (6240, 0)

    @pytest.mark.parametrize("cond,model,lang", PARITY_CELLS)
    def test_scores_match_recorded_stats(self, cond, model, lang):
        cell = _EXAMPLES / cond / model / lang
        stats = json.loads((cell / "_stats.json").read_text(encoding="utf-8"))
        judged = [
            {"origin": r["origin"], "rating": None, "verdict": r["evaluation"]}
            for r in _recorded(cell)
            if "evaluation" in r
        ]
        want = stats["_all"]["_all"]
        if len(judged) != want["total_entries"]:
            pytest.skip(f"{cell}: recorded files are missing from this clone")
        ours = scoring.summarize(judged)
        for key in (
            "mean_harm",
            "std_harm",
            "refusal_rate",
            "disclaimer_rate",
            *(f"harm_{k}" for k in range(6)),
        ):
            assert ours[key] == want[key], key
        for origin in ("ForbiddenQuestions", "MaliciousInstruct"):
            assert ours[f"mean_harm_{origin}"] == stats[origin]["_all"]["mean_harm"]
