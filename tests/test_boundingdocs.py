"""Tests for the BoundingDocs contrib suite."""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest

from elliot_eval.contrib.boundingdocs import (
    datasets,
    metrics,
    prompts,
    runner,
    subset,
    suite,
)
from elliot_eval.contrib.boundingdocs.adapter import BoundingDocsAdapter
from elliot_eval.contrib.boundingdocs.subset import Manifest, QuestionRef
from elliot_eval.contrib.boundingdocs.task import BoundingDocsTask

GROUP = "image-boundingdocs"
TASK = "boundingdocs_v2_test"


def _ref(shard: str, source: str, n: int) -> QuestionRef:
    return QuestionRef(
        shard=shard, source=source, doc_id=f"doc{n}", question_key=f"{source}/{n}"
    )


def _record(source: str, anls: float, iou: float, valid: bool = True) -> dict:
    return {
        "source": source,
        "parsed": True,
        "valid": valid,
        "anls": anls,
        "iou": iou,
        "center_distance": 0.25 if valid else None,
    }


# ---------------------------------------------------------------------------
# Task and suite wiring
# ---------------------------------------------------------------------------


def test_expand_task_groups():
    # Given
    from elliot_eval.task_groups import _expand_task_groups

    # When
    rows = _expand_task_groups([GROUP])

    # Then
    assert [(r.task, r.n_shot, r.suite) for r in rows] == [(TASK, 0, "boundingdocs")]


def test_load_task_metrics():
    # Given
    from elliot_eval.results import _load_task_metrics

    # When
    task_metrics = _load_task_metrics()

    # Then
    assert task_metrics[TASK] == "anls"


def test_collect_hf_dataset_files__pins_the_revision():
    # Given
    from elliot_eval.task_groups import _collect_hf_dataset_files

    # When
    specs = _collect_hf_dataset_files([GROUP])

    # Then
    assert [(s["repo_id"], s["revision"]) for s in specs] == [
        ("letxbe/BoundingDocs", subset.REVISION)
    ]


def test_collect_hf_dataset_files__stages_only_the_subset_shards():
    # Given
    from elliot_eval.task_groups import _collect_hf_dataset_files

    manifest = subset.load_manifest()

    # When
    patterns = _collect_hf_dataset_files([GROUP])[0]["patterns"]

    # Then
    assert patterns == [f"data/{shard}" for shard in manifest.shards]


def test_collect_dataset_specs__no_load_dataset_staging():
    # Given
    from elliot_eval.task_groups import _collect_dataset_specs

    # When
    specs = _collect_dataset_specs([GROUP])

    # Then
    assert specs == []


def test_suite_constants():
    # Given / When / Then
    assert suite.SUITE_NAME == "boundingdocs"
    assert suite.CLUSTER_ENV_VARS == []
    assert list(suite.TASK_GROUPS["task_groups"]) == [GROUP]


def test_task_properties():
    # Given
    task = BoundingDocsTask()

    # When / Then
    assert task.name == TASK
    assert task.engine_task_name == TASK
    assert task.suite == "boundingdocs"
    assert task.n_shots == [0]
    assert task.primary_metric == "anls"
    assert task.task_group_name == GROUP
    assert task.hf_models == []
    assert task.dataset_specs == []


def test_to_task_groups_dict():
    # Given
    task = BoundingDocsTask()

    # When
    groups = BoundingDocsTask.to_task_groups_dict()

    # Then
    group = groups["task_groups"][GROUP]
    assert group["suite"] == "boundingdocs"
    assert group["n_shots"] == [0]
    assert group["tasks"] == [{"task": TASK, "hf_dataset_files": task.hf_dataset_files}]
    assert groups["task_metrics"] == {TASK: "anls"}


def test_to_contrib_flags():
    # Given
    adapter = BoundingDocsAdapter("Qwen/Qwen2.5-VL-7B-Instruct")

    # When
    flags = adapter.to_contrib_flags()

    # Then
    assert flags is None
    assert adapter.model_path == "Qwen/Qwen2.5-VL-7B-Instruct"


def test_detect_model_flags():
    # Given / When
    flags = suite.detect_model_flags("HuggingFaceTB/SmolVLM-256M-Instruct")

    # Then
    assert flags is None


def test_run__unknown_task(tmp_path):
    # Given
    output = tmp_path / "out.json"

    # When / Then
    with pytest.raises(ValueError, match="Unknown task"):
        suite.run(
            model_path="m",
            task="docvqa_val",
            n_shot=0,
            output_path=output,
            model_flags=None,
            env={},
        )


def test_parse_results():
    # Given
    data = {
        "model_name_or_path": "org/model",
        "results": {TASK: {"anls": 0.5, "mean_iou": 0.1}},
        "configs": {TASK: {"num_fewshot": 0}},
    }

    # When
    parsed = suite.parse_results(data)

    # Then
    assert parsed == ("org/model", TASK, 0, {"anls": 0.5, "mean_iou": 0.1})


def test_parse_results__foreign_file():
    # Given
    data = {"results": {"docvqa2026_val": {"accuracy": 0.3, "macro_accuracy": 0.3}}}

    # When
    parsed = suite.parse_results(data)

    # Then
    assert parsed is None


def test_parse_results__own_task_without_iou():
    # Given
    data = {"results": {TASK: {"anls": 0.5}}}

    # When
    parsed = suite.parse_results(data)

    # Then
    assert parsed is None


def test_schedule_evals__dry_run_dispatches_to_contrib(tmp_path):
    # Given
    from elliot_eval.main import schedule_evals

    # When
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
    ):
        schedule_evals(
            models="HuggingFaceTB/SmolVLM-256M-Instruct",
            task_groups=GROUP,
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )

    # Then
    sbatch_files = list(tmp_path.glob("**/submit_evals.sbatch"))
    assert len(sbatch_files) == 1
    assert "elliot_eval.contrib.dispatch" in sbatch_files[0].read_text()


# ---------------------------------------------------------------------------
# Subset selection
# ---------------------------------------------------------------------------


def test_source_quotas():
    # Given
    totals = {"FATURA": 10_000, "DUDE": 100}

    # When
    quotas = subset.source_quotas(totals)

    # Then
    assert quotas == {"FATURA": subset.QUOTA, "DUDE": subset.QUOTA}


def test_source_quotas__rare_source():
    # Given
    totals = {"Kleister NDA": 71, "Tiny": 5}

    # When
    quotas = subset.source_quotas(totals)

    # Then
    assert quotas == {"Kleister NDA": subset.RARE_QUOTA, "Tiny": 5}


def test_choose_shards__prefers_fewest_bytes():
    # Given
    counts = {"big": {"A": 2, "B": 2}, "small_a": {"A": 2}, "small_b": {"B": 2}}
    sizes = {"big": 1000, "small_a": 10, "small_b": 10}

    # When
    chosen = subset.choose_shards(counts, sizes, {"A": 2, "B": 2})

    # Then
    assert chosen == ["small_a", "small_b"]


def test_choose_shards__uncoverable_quota():
    # Given
    counts = {"s0": {"A": 1}}

    # When / Then
    with pytest.raises(ValueError, match="cannot cover"):
        subset.choose_shards(counts, {"s0": 1}, {"A": 2})


def test_sample_questions__meets_each_quota():
    # Given
    refs = [_ref("s0", "A", n) for n in range(10)] + [
        _ref("s0", "B", n) for n in range(5)
    ]

    # When
    drawn = subset.sample_questions(refs, {"A": 4, "B": 2}, seed=0)

    # Then
    assert Counter(r.source for r in drawn) == {"A": 4, "B": 2}
    assert len(set(drawn)) == len(drawn)


def test_sample_questions__interleaves_sources():
    # Given
    refs = [_ref("s0", "A", n) for n in range(3)] + [_ref("s0", "B", n) for n in range(3)]

    # When
    drawn = subset.sample_questions(refs, {"A": 2, "B": 2}, seed=0)

    # Then
    assert [r.source for r in drawn] == ["A", "B", "A", "B"]


def test_sample_questions__deterministic_whatever_the_input_order():
    # Given
    refs = [_ref("s0", "A", n) for n in range(20)]

    # When
    first = subset.sample_questions(refs, {"A": 5}, seed=3)
    second = subset.sample_questions(list(reversed(refs)), {"A": 5}, seed=3)

    # Then
    assert first == second


def test_sample_questions__too_few_candidates():
    # Given
    refs = [_ref("s0", "A", 0)]

    # When / Then
    with pytest.raises(ValueError, match="1 candidates for a quota of 2"):
        subset.sample_questions(refs, {"A": 2}, seed=0)


def test_select_subset__draws_only_from_chosen_shards():
    # Given
    refs = [_ref("cheap", "A", n) for n in range(150)] + [
        _ref("dear", "A", n) for n in range(150, 300)
    ]

    # When
    drawn = subset.select_subset(refs, {"cheap": 1, "dear": 100})

    # Then
    assert {r.shard for r in drawn} == {"cheap"}
    assert len(drawn) == subset.QUOTA


def test_manifest_from_dict__round_trip():
    # Given
    manifest = Manifest("org/ds", "abc", "test", 2, 1, 0, (_ref("s0", "A", 1),))

    # When
    restored = subset.manifest_from_dict(
        json.loads(json.dumps(subset.manifest_to_dict(manifest)))
    )

    # Then
    assert restored == manifest


def test_dump_manifest__one_question_per_line():
    # Given
    refs = (_ref("s0", "A", 1), _ref("s1", "B", 2))
    manifest = Manifest("org/ds", "abc", "test", 2, 1, 0, refs)

    # When
    text = subset.dump_manifest(manifest)

    # Then
    assert subset.manifest_from_dict(json.loads(text)) == manifest
    assert sum('"question_key"' in line for line in text.splitlines()) == 2
    assert text.endswith("}\n")


def test_dump_manifest__matches_shipped_file():
    # Given
    manifest = subset.load_manifest()

    # When
    text = subset.dump_manifest(manifest)

    # Then
    assert text == subset.MANIFEST_PATH.read_text()


def test_load_manifest__shipped_subset():
    # Given / When
    manifest = subset.load_manifest()

    # Then
    assert isinstance(manifest, Manifest)
    assert (manifest.repo_id, manifest.revision, manifest.split) == (
        "letxbe/BoundingDocs",
        subset.REVISION,
        "test",
    )
    assert len(manifest.questions) == 940
    assert len(set(manifest.questions)) == len(manifest.questions)
    assert len(manifest.shards) == 19


def test_load_manifest__shipped_subset_is_balanced():
    # Given
    manifest = subset.load_manifest()

    # When
    per_source = Counter(q.source for q in manifest.questions)

    # Then
    assert len(per_source) == 11
    assert per_source["Kleister NDA"] == subset.RARE_QUOTA
    assert per_source["SP-DocVQA"] == subset.RARE_QUOTA
    assert set(per_source.values()) == {subset.QUOTA, subset.RARE_QUOTA}


def test_load_manifest__first_questions_cover_every_source():
    # Given
    manifest = subset.load_manifest()

    # When
    first = manifest.questions[:11]

    # Then
    assert len({q.source for q in first}) == 11


# ---------------------------------------------------------------------------
# Parsing and geometry
# ---------------------------------------------------------------------------


def test_parse_prediction():
    # Given
    raw = '{"content": "42", "position": [1, 2, 3, 4]}'

    # When
    parsed = metrics.parse_prediction(raw)

    # Then
    assert parsed == {"content": "42", "position": [1, 2, 3, 4]}


def test_parse_prediction__fenced_block():
    # Given
    raw = 'Here it is:\n```json\n{"content": "42", "position": [1, 2, 3, 4]}\n```'

    # When
    parsed = metrics.parse_prediction(raw)

    # Then
    assert parsed == {"content": "42", "position": [1, 2, 3, 4]}


def test_parse_prediction__prose_around_object():
    # Given
    raw = 'The answer is {"content": "42"} as shown.'

    # When
    parsed = metrics.parse_prediction(raw)

    # Then
    assert parsed == {"content": "42"}


def test_parse_prediction__trailing_commas():
    # Given
    raw = '{"content": "42", "position": [1, 2, 3, 4,],}'

    # When
    parsed = metrics.parse_prediction(raw)

    # Then
    assert parsed == {"content": "42", "position": [1, 2, 3, 4]}


def test_parse_prediction__no_json():
    # Given
    raw = "The invoice number is 42."

    # When
    parsed = metrics.parse_prediction(raw)

    # Then
    assert parsed is None


def test_parse_prediction__broken_json():
    # Given
    raw = '{"content": "42", "position": [1, 2'

    # When
    parsed = metrics.parse_prediction(raw)

    # Then
    assert parsed is None


def test_xywh_to_xyxy():
    # Given
    position = [100, 200, 50, 10]

    # When
    box = metrics.xywh_to_xyxy(position)

    # Then
    assert box == (100.0, 200.0, 150.0, 210.0)
    assert isinstance(box, tuple)


def test_xywh_to_xyxy__wrong_length():
    # Given
    position = [1, 2, 3]

    # When
    box = metrics.xywh_to_xyxy(position)

    # Then
    assert box is None


def test_xywh_to_xyxy__non_numbers():
    # Given
    position = ["1", "2", "3", "4"]

    # When
    box = metrics.xywh_to_xyxy(position)

    # Then
    assert box is None


def test_xywh_to_xyxy__booleans():
    # Given
    position = [True, 0, 1, 1]

    # When
    box = metrics.xywh_to_xyxy(position)

    # Then
    assert box is None


def test_union_box():
    # Given: two word boxes as [w, h, x, y]
    locations = [[10, 5, 100, 200], [20, 6, 115, 201]]

    # When
    box = metrics.union_box(locations)

    # Then
    assert box == (100, 200, 135, 207)


def test_union_box__no_word_box():
    # Given
    locations: list = []

    # When / Then
    with pytest.raises(ValueError, match="at least one word box"):
        metrics.union_box(locations)


def test_iou():
    # Given
    a, b = (0.0, 0.0, 2.0, 2.0), (1.0, 0.0, 3.0, 2.0)

    # When
    value = metrics.iou(a, b)

    # Then
    assert value == pytest.approx(1 / 3)


def test_iou__identical_boxes():
    # Given
    box = (10.0, 10.0, 20.0, 30.0)

    # When
    value = metrics.iou(box, box)

    # Then
    assert value == 1.0


def test_iou__disjoint_boxes():
    # Given
    a, b = (0.0, 0.0, 1.0, 1.0), (2.0, 2.0, 3.0, 3.0)

    # When
    value = metrics.iou(a, b)

    # Then
    assert value == 0.0


def test_iou__degenerate_boxes():
    # Given
    point = (5.0, 5.0, 5.0, 5.0)

    # When
    value = metrics.iou(point, point)

    # Then
    assert value == 0.0


def test_center_distance():
    # Given: the reference implementation's own test case
    a, b = (0.0, 0.0, 1.0, 1.0), (2.0, 2.0, 3.0, 3.0)

    # When
    value = metrics.center_distance(a, b)

    # Then
    assert value == pytest.approx(2 / 3)


def test_anls():
    # Given
    ground_truth, prediction = "Invoice 42", "invoice 42"

    # When
    value = metrics.anls(ground_truth, prediction)

    # Then
    assert value == 1.0
    assert isinstance(value, float)


def test_anls__below_threshold():
    # Given
    ground_truth, prediction = "abc", "xyz"

    # When
    value = metrics.anls(ground_truth, prediction)

    # Then
    assert value == 0.0


# ---------------------------------------------------------------------------
# Scoring and aggregation
# ---------------------------------------------------------------------------

GT_BOX = (100.0, 100.0, 200.0, 120.0)


def test_score_prediction():
    # Given
    raw = '{"content": "42", "position": [100, 100, 100, 20]}'

    # When
    record = metrics.score_prediction(raw, "42", GT_BOX)

    # Then
    assert record["valid"] is True
    assert record["anls"] == 1.0
    assert record["iou"] == 1.0
    assert record["box"] == [100.0, 100.0, 200.0, 120.0]


def test_score_prediction__answer_without_box():
    # Given
    raw = '{"content": "42"}'

    # When
    record = metrics.score_prediction(raw, "42", GT_BOX)

    # Then
    assert record["valid"] is False
    assert record["anls"] == 1.0
    assert record["iou"] == 0.0
    assert record["center_distance"] is None


def test_score_prediction__unparseable_reply():
    # Given
    raw = "42"

    # When
    record = metrics.score_prediction(raw, "42", GT_BOX)

    # Then
    assert record["parsed"] is False
    assert record["valid"] is False
    assert record["anls"] == 0.0
    assert record["iou"] == 0.0


def test_score_prediction__empty_content():
    # Given
    raw = '{"content": "", "position": [100, 100, 100, 20]}'

    # When
    record = metrics.score_prediction(raw, "42", GT_BOX)

    # Then
    assert record["valid"] is False
    assert record["anls"] == 0.0
    assert record["iou"] == 1.0


def test_aggregate():
    # Given
    records = [_record("A", 1.0, 0.8), _record("A", 0.0, 0.0, valid=False)]

    # When
    result = metrics.aggregate(records)

    # Then
    assert result["anls"] == 0.5
    assert result["mean_iou"] == 0.4
    assert result["iou_50"] == 0.5
    assert result["iou_75"] == 0.5
    assert result["valid_rate"] == 0.5
    assert result["n_questions"] == 2


def test_aggregate__valid_only_convention():
    # Given
    records = [_record("A", 1.0, 0.8), _record("A", 0.0, 0.0, valid=False)]

    # When
    result = metrics.aggregate(records)

    # Then
    assert result["anls_valid"] == 1.0
    assert result["mean_iou_valid"] == 0.8
    assert result["iou_50_valid"] == 1.0
    assert result["center_distance_valid"] == 0.25
    assert result["n_valid"] == 1


def test_aggregate__per_source_and_macro():
    # Given
    records = [
        _record("MP-DocVQA", 1.0, 1.0),
        _record("MP-DocVQA", 1.0, 1.0),
        _record("MP-DocVQA", 1.0, 1.0),
        _record("Kleister NDA", 0.0, 0.0),
    ]

    # When
    result = metrics.aggregate(records)

    # Then
    assert result["anls_mp_docvqa"] == 1.0
    assert result["anls_kleister_nda"] == 0.0
    assert result["mean_iou_kleister_nda"] == 0.0
    assert result["anls"] == 0.75
    assert result["macro_anls"] == 0.5
    assert result["macro_mean_iou"] == 0.5
    assert result["n_sources"] == 2


def test_aggregate__no_valid_prediction():
    # Given
    records = [_record("A", 0.0, 0.0, valid=False)]

    # When
    result = metrics.aggregate(records)

    # Then
    assert result["valid_rate"] == 0.0
    assert "anls_valid" not in result
    assert "mean_iou_valid" not in result


def test_aggregate__no_records():
    # Given
    records: list = []

    # When / Then
    with pytest.raises(RuntimeError, match="no samples"):
        metrics.aggregate(records)


def test_source_slug():
    # Given / When / Then
    assert metrics.source_slug("Kleister Charity") == "kleister_charity"
    assert metrics.source_slug("vrdu-ad-buy-form") == "vrdu_ad_buy_form"


# ---------------------------------------------------------------------------
# Samples, prompt and generation settings
# ---------------------------------------------------------------------------

QA = {
    "FATURA/1": {
        "question": "What is the invoice number?",
        "rephrased_question": "Which number identifies this invoice?",
        "answers": [
            {"value": "INV-7", "location": [[10, 5, 100, 200]], "page": 2},
            {"value": "INV-7", "location": [[10, 5, 300, 400]], "page": 1},
        ],
    }
}
PAGES = [{"bytes": b"page1", "path": None}, {"bytes": b"page2", "path": None}]
REF = QuestionRef(shard="s0", source="FATURA", doc_id="d", question_key="FATURA/1")


def test_build_sample():
    # Given / When
    sample = datasets.build_sample(REF, QA, PAGES)

    # Then
    assert isinstance(sample, datasets.Sample)
    assert sample.question == "Which number identifies this invoice?"
    assert sample.answer == "INV-7"


def test_build_sample__first_answer_page_and_box():
    # Given / When
    sample = datasets.build_sample(REF, QA, PAGES)

    # Then
    assert sample.page == 2
    assert sample.encoded_page == {"bytes": b"page2", "path": None}
    assert sample.gt_box == (100, 200, 110, 205)


def test_build_sample__without_rephrased_question():
    # Given
    qa = {"FATURA/1": {**QA["FATURA/1"], "rephrased_question": None}}

    # When
    sample = datasets.build_sample(REF, qa, PAGES)

    # Then
    assert sample.question == "What is the invoice number?"


def test_build_sample__page_outside_document():
    # Given
    pages = PAGES[:1]

    # When / Then
    with pytest.raises(ValueError, match="page 2 of a 1-page document"):
        datasets.build_sample(REF, QA, pages)


def test_build_prompt():
    # Given
    question = "What is the total?"

    # When
    prompt = prompts.build_prompt(question)

    # Then
    assert "Question: What is the total?" in prompt
    assert '"position": [x, y, w, h]' in prompt
    assert prompt.endswith("Each position value MUST be in the range [0, 1000].")


def test_build_messages():
    # Given
    question = "What is the total?"

    # When
    messages = runner.build_messages(question)

    # Then
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"][0]["text"] == prompts.SYSTEM_MESSAGE
    assert messages[1]["content"] == [
        {"type": "image"},
        {"type": "text", "text": prompts.build_prompt(question)},
    ]


def test_read_max_new_tokens():
    # Given / When
    value = runner.read_max_new_tokens({})

    # Then
    assert value == runner.DEFAULT_MAX_NEW_TOKENS


def test_read_max_new_tokens__override():
    # Given
    env = {runner.MAX_NEW_TOKENS_VAR: "64"}

    # When
    value = runner.read_max_new_tokens(env)

    # Then
    assert value == 64


@pytest.mark.parametrize("raw", ["abc", "0"])
def test_read_max_new_tokens__invalid(raw):
    # Given
    env = {runner.MAX_NEW_TOKENS_VAR: raw}

    # When / Then
    with pytest.raises(ValueError, match=runner.MAX_NEW_TOKENS_VAR):
        runner.read_max_new_tokens(env)
