"""Tests for the Elliot localization contrib suite.

Parity with the original evaluator is shown in two ways here: the copied files
must hash to their source (``TestVendoredCode``), and the prompts, parsing and
scoring are pinned to values computed by that code. A full comparison against
a checkout of the original repository is described in the suite README.
"""

import hashlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

TASK_VAL = "loc_box_refcocog_val"
TASK_TEST = "loc_box_refcocog_test"


def _referring_record(expression="the red car", **extra):
    return {
        "dataset_name": "RefCOCOg_val",
        "task_name": "referring_object_detection",
        "categories": [expression],
        "benchmark_dataset": "RefCOCOg_val",
        "benchmark_family": "referring",
        "benchmark_protocol": "box",
        **extra,
    }


def _vendor_sources():
    from oellm.contrib.elliot_localization import _vendor

    return _vendor.SOURCES


class TestVendoredCode:
    """Each copied file is its source byte-for-byte, except the listed import lines."""

    @pytest.mark.parametrize("name", sorted(_vendor_sources()))
    def test_matches_source_hash(self, name):
        from oellm.contrib.elliot_localization import _vendor

        _source_path, sha256, substitutions = _vendor.SOURCES[name]
        text = (Path(_vendor.__file__).parent / name).read_text(encoding="utf-8")
        header = _vendor.attribution(name)
        assert text.startswith(header), f"{name} lacks its attribution header"
        text = text[len(header) :]
        for original, replacement in substitutions:
            assert text.count(replacement) == 1, replacement
            text = text.replace(replacement, original)
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == sha256

    def test_rex_omni_license_is_shipped(self):
        from oellm.contrib.elliot_localization import _vendor

        folder = Path(_vendor.__file__).parent
        assert "IDEA License 1.0" in (folder / "LICENSE-Rex-Omni").read_text()

    def test_every_vendored_file_is_listed(self):
        from oellm.contrib.elliot_localization import _vendor

        folder = Path(_vendor.__file__).parent
        on_disk = {
            p.relative_to(folder).as_posix()
            for p in folder.rglob("*")
            if p.is_file()
            and (p.suffix in (".py", ".c", ".cpp", ".h") or p.name == "pyproject.toml")
            and p != folder / "__init__.py"
        }
        assert on_disk == set(_vendor.SOURCES)

    def test_every_vendored_module_imports_first(self):
        """The copies import each other as a package, whichever is loaded first."""
        for name in sorted(_vendor_sources()):
            if (
                not name.endswith(".py")
                or name
                in (
                    "run.py",
                    "baseline_vllm.py",
                    "other_metric.py",
                    "coco_lvis_metric.py",
                )
                or name.startswith("elliot_vllm_plugin/")
            ):
                # C sources; GPU/scoring dependencies; builds FastEvaluate; the
                # plugin is its own installed package (imported as elliot_vllm)
                continue
            module = name.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
            code = f"import oellm.contrib.elliot_localization._vendor.{module}"
            result = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True
            )
            assert result.returncode == 0, (name, result.stderr)


OCR_TASKS = [
    "loc_ocr_totaltext",
    "loc_ocr_sroie",
    "loc_ocr_ic15",
    "loc_ocr_hiertext",
]

REFCOCO_TASKS = [
    f"loc_box_{name}_{split}"
    for name in ("refcoco", "refcocoplus")
    for split in ("val", "testa", "testb")
]
ODINW_DATASETS = [
    "AerialMaritimeDrone",
    "Aquarium",
    "CottontailRabbits",
    "EgoHands",
    "NorthAmericaMushrooms",
    "Packages",
    "PascalVOC",
    "Raccoon",
    "ShellfishOpenImages",
    "VehiclesOpenImages",
    "pistols",
    "pothole",
    "thermalDogsAndPeople",
]
ODINW_TASKS = [f"loc_box_odinw13_{name.lower()}" for name in ODINW_DATASETS]
REFSPATIAL_TASKS = [
    "loc_point_refspatial_location",
    "loc_point_refspatial_placement",
    "loc_point_refspatial_unseen",
]

POINT_TASKS = [
    "loc_point_coco",
    "loc_point_lvis",
    "loc_point_dense200",
    "loc_point_visdrone",
    "loc_point_humanref",
    "loc_point_refcocog_val",
    "loc_point_refcocog_test",
]


class TestSuiteWiring:
    def test_registered_with_the_registry(self):
        from oellm import registry

        assert (
            registry.get_suite("elliot_localization").SUITE_NAME == "elliot_localization"
        )

    def test_groups_expand_to_tasks(self):
        from oellm.task_groups import _expand_task_groups

        def expand(group):
            return [(r.task, r.n_shot, r.suite) for r in _expand_task_groups([group])]

        both = [
            (TASK_VAL, 0, "elliot_localization"),
            (TASK_TEST, 0, "elliot_localization"),
        ]
        assert expand("localization-refcocog") == both
        assert expand("loc-box-refcocog-val") == [both[0]]
        assert expand("loc-box-refcocog-test") == [both[1]]
        assert expand("loc-box-humanref") == [
            ("loc_box_humanref", 0, "elliot_localization")
        ]
        assert [t for t, _, _ in expand("localization")] == [
            TASK_VAL,
            TASK_TEST,
            "loc_box_humanref",
            "loc_box_visdrone",
            "loc_box_dense200",
            "loc_box_doclaynet",
            "loc_box_m6doc",
            "loc_box_coco",
            "loc_box_lvis",
            *OCR_TASKS,
            *POINT_TASKS,
            "loc_gui_screenspot_v2",
            "loc_gui_screenspot_pro",
            *REFCOCO_TASKS,
            *ODINW_TASKS,
            *REFSPATIAL_TASKS,
        ]
        assert len(expand("localization")) == 44
        assert [t for t, _, _ in expand("localization-refcoco")] == REFCOCO_TASKS
        assert [t for t, _, _ in expand("localization-odinw13")] == ODINW_TASKS
        assert [t for t, _, _ in expand("localization-refspatial")] == REFSPATIAL_TASKS
        assert [t for t, _, _ in expand("localization-ocr")] == OCR_TASKS
        assert [t for t, _, _ in expand("localization-coco-lvis")] == [
            "loc_box_coco",
            "loc_box_lvis",
        ]
        assert [t for t, _, _ in expand("localization-point")] == POINT_TASKS
        assert [t for t, _, _ in expand("localization-gui")] == [
            "loc_gui_screenspot_v2",
            "loc_gui_screenspot_pro",
        ]

    def test_headline_metric_and_its_scale(self):
        from oellm.results import METRIC_NATIVE_SCALE, _load_task_metrics

        metrics = _load_task_metrics()
        assert metrics[TASK_VAL] == metrics[TASK_TEST] == "Acc@IoU0.5"
        for task in ("humanref", "visdrone", "dense200", "doclaynet", "m6doc"):
            assert metrics[f"loc_box_{task}"] == "F1@mean"
        assert METRIC_NATIVE_SCALE["Acc@IoU0.5"] == METRIC_NATIVE_SCALE["F1@mean"] == 1.0

    @pytest.mark.parametrize(
        ("task", "images"),
        [
            ("loc_box_humanref", "humanref.tar.gz"),
            ("loc_box_visdrone", "visdrone.tar.gz"),
            ("loc_box_dense200", "dense200.tar.gz"),
            ("loc_box_doclaynet", "doclaynet.tar.gz"),
            ("loc_box_m6doc", "m6doc.tar.gz"),
        ],
    )
    def test_each_benchmark_downloads_its_own_files(self, task, images):
        from oellm.contrib.elliot_localization.benchmarks import BENCHMARKS

        b = BENCHMARKS[task]
        assert b.annotations == f"_annotations/box_eval/{b.dataset}.jsonl"
        assert b.images == images

    def test_login_node_downloads_only_what_the_tasks_read(self):
        from oellm.task_groups import _collect_hf_dataset_files

        assert _collect_hf_dataset_files(["loc-box-refcocog-val"]) == [
            {
                "repo_id": "Mountchicken/Rex-Omni-EvalData",
                "patterns": ["_annotations/box_eval/RefCOCOg_val.jsonl", "coco.tar.gz"],
                "revision": "daff862ba483f56ccaba9af5a12e118a9372ede8",
            }
        ]

    def test_missing_images_stop_the_run(self, fake_model, tmp_path):
        from oellm.contrib.elliot_localization import suite

        Path(fake_model["ELLIOT_LOC_EVALDATA_DIR"], "coco/train2014/2.jpg").unlink()
        with pytest.raises(FileNotFoundError, match="1 images are missing"):
            suite.run(
                model_path="/m/fake",
                task=TASK_VAL,
                n_shot=0,
                output_path=tmp_path / "out.json",
                model_flags="fake",
                env={**fake_model, "ELLIOT_LOC_WORK_ROOT": str(tmp_path / "work")},
            )

    def test_unknown_task_is_rejected(self, tmp_path):
        from oellm.contrib.elliot_localization import suite

        with pytest.raises(ValueError, match="Unknown task"):
            suite.run(
                model_path="Qwen/Qwen3.5-2B",
                task="refcoco_bbox_rec_val",
                n_shot=0,
                output_path=tmp_path / "out.json",
                model_flags=None,
                env={},
            )


class TestRecipes:
    def test_qwen35_is_detected(self):
        from oellm.contrib.elliot_localization import suite

        assert suite.detect_model_flags("Qwen/Qwen3.5-2B") == "qwen35"
        assert suite.detect_model_flags("/models/Qwen3_5-9B-Instruct") == "qwen35"

    def test_unknown_model_is_refused_not_guessed(self):
        from oellm.contrib.elliot_localization import suite

        with pytest.raises(ValueError, match="no recipe"):
            suite.detect_model_flags("/path/to/checkpoint-1000")

    def test_recipe_matches_the_reviewed_baseline_config(self):
        """evaluator/configs/baselines/qwen35_vllm.json without model_path and name."""
        from oellm.contrib.elliot_localization.adapter import recipe_config

        config = recipe_config("qwen35", "/models/Qwen3.5-2B")
        assert config == {
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.85,
            "max_num_seqs": 16,
            "enforce_eager": False,
            "repetition_penalty": 1.05,
            "family": "qwen",
            "max_model_len": 32768,
            "name": "qwen35:Qwen3.5-2B",
            "model_path": "/models/Qwen3.5-2B",
        }

    def test_elliot_recipe_matches_the_reviewed_release_config(self):
        """evaluator/configs/current/elliot_vllm.json with family "elliot", without
        model_path, name and output_format."""
        from oellm.contrib.elliot_localization import suite
        from oellm.contrib.elliot_localization.adapter import RECIPES, recipe_config

        path = "/models/elliot-vl-2b-v1.2-sft-25k-step"
        assert suite.detect_model_flags(path) == "elliot"
        assert RECIPES["elliot"]["adapter"] == "elliot_vllm"
        assert RECIPES["elliot"]["prompt_family"] == "elliot"
        assert recipe_config("elliot", path) == {
            "family": "elliot",
            "max_model_len": 16384,
            "max_num_seqs": 16,
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.8,
            "enforce_eager": False,
            "repetition_penalty": 1.05,
            "max_pixels": 4194304,
            "min_pixels": 65536,
            "name": "elliot:elliot-vl-2b-v1.2-sft-25k-step",
            "model_path": path,
        }

    def test_cached_checkpoint_becomes_a_plain_folder(self, tmp_path, monkeypatch):
        """A cached snapshot holds symlinks into blobs/; the folder holds files."""
        import huggingface_hub

        from oellm.contrib.elliot_localization.adapter import checkpoint_dir

        blobs, snap = tmp_path / "blobs", tmp_path / "snapshots" / "abcdef1234567890"
        blobs.mkdir()
        snap.mkdir(parents=True)
        for name, text in (("config.json", "{}"), ("modeling_x.py", "from .y import z")):
            (blobs / f"hash-{name}").write_text(text)
            (snap / name).symlink_to(blobs / f"hash-{name}")
        monkeypatch.setattr(
            huggingface_hub, "snapshot_download", lambda *a, **k: str(snap)
        )
        env = {"HF_HOME": str(tmp_path / "home")}
        out = Path(checkpoint_dir("org/elliot-vl-sft", env))
        assert out.name == "org__elliot-vl-sft@abcdef123456"
        assert not (out / "modeling_x.py").is_symlink()
        assert (out / "modeling_x.py").read_text() == "from .y import z"
        assert checkpoint_dir("org/elliot-vl-sft", env) == str(out)  # made once
        assert checkpoint_dir(str(snap), env) == str(snap)  # local folders as they are

    def test_elliot_adapter_is_wired_and_its_plugin_required(self, monkeypatch):
        import importlib.metadata

        from oellm.contrib.elliot_localization import adapter
        from oellm.contrib.elliot_localization._vendor import run

        module = run.ADAPTER_MODULES["elliot_vllm"]
        assert module.endswith("_vendor.elliot_vllm_adapter")
        assert callable(importlib.import_module(module).create_adapter)
        assert (adapter.PLUGIN_DIR / "pyproject.toml").is_file()
        monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [])
        with pytest.raises(RuntimeError, match="Elliot vLLM plugin"):
            adapter.check_plugin("elliot")
        adapter.check_plugin("qwen35")

    def test_max_num_seqs_can_be_raised_per_job(self):
        from oellm.contrib.elliot_localization.adapter import recipe_config

        env = {"ELLIOT_LOC_MAX_NUM_SEQS": "128"}
        assert recipe_config("qwen35", "/m/Qwen3.5-2B", env)["max_num_seqs"] == 128
        assert recipe_config("qwen35", "/m/Qwen3.5-2B", {})["max_num_seqs"] == 16
        with pytest.raises(ValueError, match="positive integer"):
            recipe_config("qwen35", "/m/Qwen3.5-2B", {"ELLIOT_LOC_MAX_NUM_SEQS": "0"})


class TestPromptsAndParsing:
    """Pinned to the evaluator's output; a change here changes scores.

    ``elliot`` and ``elliot-loc`` are the evaluator's prompt families for the
    Elliot models. No recipe in this suite uses them yet; they are pinned
    because the vendored prompt code defines them.
    """

    @pytest.mark.parametrize(
        ("family", "prompt"),
        [
            (
                "qwen",
                'Locate "the red car". Return only [x1, y1, x2, y2] with coordinates '
                "in integers from 0 to 1000.",
            ),
            (
                "elliot",
                'Locate "the red car". Return only [x1, y1, x2, y2] with coordinates '
                "in decimal values from 0 to 1.",
            ),
            (
                "rex-omni",
                "Detect the red car. Output the bounding box coordinates in "
                "[x0, y0, x1, y1] format.",
            ),
            ("elliot-loc", "Locate every region matching the description: the red car."),
        ],
    )
    def test_referring_prompt(self, family, prompt):
        from oellm.contrib.elliot_localization._vendor import run

        assert run.prompt_for(_referring_record(), family) == prompt

    def test_prompt_never_sees_the_answer(self):
        from oellm.contrib.elliot_localization._vendor import run

        a = run.prompt_for(_referring_record(gt={"x": [[1, 2, 3, 4]]}), "qwen")
        b = run.prompt_for(_referring_record(gt={"x": [[9, 9, 99, 99]]}), "qwen")
        assert a == b

    def test_qwen_box_is_scaled_to_pixels(self):
        from oellm.contrib.elliot_localization._vendor.localization_parsing import _parse

        assert _parse("[100, 200, 300, 400]", _referring_record(), "qwen", 640, 480) == {
            "the red car": [[64.0, 96.0, 192.0, 192.0]]
        }

    def test_corners_are_sorted_and_clamped(self):
        from oellm.contrib.elliot_localization._vendor.localization_parsing import _parse

        assert _parse(
            "(1200, 400, 300, -5)", _referring_record(), "qwen", 1000, 1000
        ) == {"the red car": [[300.0, 0.0, 1000.0, 400.0]]}

    def test_no_box_means_no_prediction(self):
        from oellm.contrib.elliot_localization._vendor.localization_parsing import _parse

        assert _parse("I cannot see it.", _referring_record(), "qwen", 640, 480) == {}


class TestRecords:
    def test_records_carry_the_manifest_fields(self, tmp_path):
        from oellm.contrib.elliot_localization.benchmarks import BENCHMARKS
        from oellm.contrib.elliot_localization.data import build_records

        annotations = tmp_path / "_annotations/box_eval/RefCOCOg_val.jsonl"
        annotations.parent.mkdir(parents=True)
        row = {
            "image_path": "coco/train2014/a.jpg",
            "gt": {"the red car": [[1.0, 2.0, 3.0, 4.0]]},
            "categories": ["the red car"],
            "dataset_name": "RefCOCOg_val",
            "task_name": "referring_object_detection",
        }
        annotations.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
        records = build_records(BENCHMARKS[TASK_VAL], tmp_path, Path("/EvalData"))
        assert records[1] == {
            **row,
            "source_row": 1,
            "benchmark_dataset": "RefCOCOg_val",
            "benchmark_family": "referring",
            "benchmark_protocol": "box",
            "sample_id": "box:RefCOCOg_val:000001",
            "target_count": 1,
            "image_file": "/EvalData/coco/train2014/a.jpg",
        }

    def test_wrong_dataset_in_the_file_is_refused(self, tmp_path):
        from oellm.contrib.elliot_localization.benchmarks import BENCHMARKS
        from oellm.contrib.elliot_localization.data import build_records

        annotations = tmp_path / "_annotations/box_eval/RefCOCOg_val.jsonl"
        annotations.parent.mkdir(parents=True)
        annotations.write_text(
            json.dumps({"dataset_name": "RefCOCOg_test", "gt": {}}) + "\n"
        )
        with pytest.raises(ValueError, match="expected 'RefCOCOg_val'"):
            build_records(BENCHMARKS[TASK_VAL], tmp_path, Path("/EvalData"))

    def test_screenspot_v2_rows(self, tmp_path):
        """Desktop, mobile, web order; [x, y, w, h] boxes become [x1, y1, x2, y2]."""
        from oellm.contrib.elliot_localization.benchmarks import BENCHMARKS
        from oellm.contrib.elliot_localization.data import build_records

        for part, name in (
            ("desktop", "pc_a.png"),
            ("mobile", "m_b.png"),
            ("web", "w_c.png"),
        ):
            (tmp_path / f"screenspot_{part}_v2.json").write_text(
                json.dumps(
                    [
                        {
                            "img_filename": name,
                            "bbox": [10, 20, 30, 40],
                            "instruction": f"open {part}",
                            "data_type": "icon",
                            "data_source": part,
                        }
                    ]
                )
            )
        records = build_records(
            BENCHMARKS["loc_gui_screenspot_v2"], tmp_path, Path("/img")
        )
        assert [r["data_source"] for r in records] == ["desktop", "mobile", "web"]
        assert records[1] == {
            "image_path": "screenspotv2_image/m_b.png",
            "categories": ["open mobile"],
            "gt": {"open mobile": [[10.0, 20.0, 40.0, 60.0]]},
            "task_name": "gui_pointing",
            "data_source": "mobile",
            "data_type": "icon",
            "dataset_name": "screenspot_v2",
            "source_row": 1,
            "benchmark_dataset": "screenspot_v2",
            "benchmark_family": "gui_grounding",
            "benchmark_protocol": "gui",
            "sample_id": "gui:screenspot_v2:000001",
            "target_count": 1,
            "image_file": "/img/screenspotv2_image/m_b.png",
        }

    def test_screenspot_pro_rows_follow_annotation_file_order(self, tmp_path):
        from oellm.contrib.elliot_localization.benchmarks import BENCHMARKS
        from oellm.contrib.elliot_localization.data import build_records

        (tmp_path / "annotations").mkdir()
        for app in ("zotero_win", "android_mac"):
            (tmp_path / "annotations" / f"{app}.json").write_text(
                json.dumps(
                    [
                        {
                            "img_filename": f"{app}/s.png",
                            "bbox": [1, 2, 3, 4],
                            "instruction": f"click {app}",
                            "ui_type": "text",
                            "group": "Dev",
                        }
                    ]
                )
            )
        records = build_records(BENCHMARKS["loc_gui_screenspot_pro"], tmp_path, tmp_path)
        assert [r["image_path"] for r in records] == [
            "images/android_mac/s.png",
            "images/zotero_win/s.png",
        ]
        assert records[0]["gt"] == {"click android_mac": [[1.0, 2.0, 3.0, 4.0]]}
        assert (records[0]["data_type"], records[0]["data_source"]) == ("text", "Dev")
        assert records[0]["sample_id"] == "gui:sspro:000000"

    def test_zip_archives_are_extracted(self, tmp_path):
        import zipfile

        from oellm.contrib.elliot_localization.data import extract_once

        archive = tmp_path / "screenspotv2_image.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("screenspotv2_image/a.png", b"png")
        extract_once(archive, tmp_path / "out")
        assert (tmp_path / "out/screenspotv2_image/a.png").read_bytes() == b"png"

    def test_extraction_happens_once(self, tmp_path):
        import io
        import tarfile

        from oellm.contrib.elliot_localization.data import extract_once

        tarball = tmp_path / "coco.tar.gz"
        with tarfile.open(tarball, "w:gz") as archive:
            payload = b"jpeg"
            info = tarfile.TarInfo("coco/train2014/a.jpg")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        dest = tmp_path / "extracted"
        extract_once(tarball, dest)
        assert (dest / "coco/train2014/a.jpg").read_bytes() == b"jpeg"
        (dest / "coco/train2014/a.jpg").unlink()
        extract_once(tarball, dest)  # stamp present: not extracted again
        assert not (dest / "coco/train2014/a.jpg").exists()


def _row(sample, box, status="ok"):
    return {
        "sample_id": sample,
        "dataset_name": "RefCOCOg_val",
        "task_name": "referring_object_detection",
        "benchmark_dataset": "RefCOCOg_val",
        "benchmark_family": "referring",
        "benchmark_protocol": "box",
        "gt": {"car": [[0.0, 0.0, 10.0, 10.0]]},
        "predictions": {"car": [box]} if box else {},
        "extracted_predictions": {"car": [box]} if box else {},
        "status": status,
    }


class TestScoring:
    def test_referring_accuracy_uses_the_first_box_at_iou_half(self):
        from oellm.contrib.elliot_localization.metrics import referring_accuracy

        rows = [
            _row("a", [0.0, 0.0, 10.0, 10.0]),  # IoU 1
            _row("b", [0.0, 0.0, 10.0, 5.0]),  # IoU 0.5: counts
            _row("c", [0.0, 0.0, 10.0, 4.9]),  # IoU 0.49
            _row("d", None),  # nothing parsed
            _row("e", [0.0, 0.0, 10.0, 10.0], status="error"),
        ]
        assert referring_accuracy(rows) == pytest.approx(2 / 5)

    def test_gui_accuracy_takes_the_centre_of_a_box(self):
        from oellm.contrib.elliot_localization.metrics import gui_accuracy

        def row(pred, data_type="text", source="web"):
            return {
                "gt": {"x": [[0.0, 0.0, 10.0, 10.0]]},
                "predictions": {"x": [pred]} if pred else {},
                "data_type": data_type,
                "data_source": source,
            }

        rows = [
            row([5.0, 5.0]),  # point inside
            row([0.0, 0.0, 10.0, 10.0]),  # box centre (5, 5) inside
            row([8.0, 8.0, 30.0, 30.0], "icon"),  # centre (19, 19) outside
            row(None, "icon", "mobile"),  # nothing parsed
        ]
        assert gui_accuracy(rows) == {
            "accuracy": 0.5,
            "n": 4,
            "by_type": {"icon": 0.0, "text": 1.0},
            "by_source": {"mobile": 0.0, "web": 2 / 3},
        }

    def test_diagnostics(self):
        from oellm.contrib.elliot_localization.metrics import diagnostics

        rows = [_row("a", [0.0, 0.0, 10.0, 10.0]), _row("d", None)]
        assert diagnostics(rows) == {
            "samples": 2,
            "invalid_target_dimensions": 0,
            "errors": 0,
            "nonempty_predictions": 1,
            "predicted_targets": 1,
            "ground_truth_targets": 2,
        }

    def test_accuracy_is_added_to_referring_boxes_only(self, tmp_path):
        """RefCOCOg names Acc@IoU0.5 for its boxes, not for its points."""
        from oellm.contrib.elliot_localization import metrics

        with patch.object(
            metrics, "rex_score", side_effect=lambda _path, coco_gt=None: {"F1@0.5": 0.5}
        ):
            box = metrics.score_group([_row("a", [0.0, 0.0, 10.0, 10.0])], tmp_path)
            point = metrics.score_group(
                [dict(_row("b", [5.0, 5.0]), benchmark_protocol="point")], tmp_path
            )
        assert box == {"F1@0.5": 0.5, "Acc@IoU0.5": 1.0}
        assert point == {"F1@0.5": 0.5}

    def test_rex_scorer_on_ground_truth_is_perfect(self, tmp_path):
        """The evaluator's own selftest: GT as prediction scores F1 = 1 at every IoU."""
        pytest.importorskip("pycocotools")
        pytest.importorskip("shapely")
        from oellm.contrib.elliot_localization.metrics import IOU_SWEEP, score

        rows = [_row(str(i), [0.0, 0.0, 10.0, 10.0]) for i in range(5)]
        (group,) = score(rows, tmp_path)["datasets"].values()
        assert group["metrics"]["Acc@IoU0.5"] == 1.0
        assert group["metrics"]["F1@mean"] == pytest.approx(1.0)
        assert {f"F1@{iou}" for iou in IOU_SWEEP} <= set(group["metrics"])
        assert group["primary_metric"] == 1.0


@pytest.fixture
def fake_model(monkeypatch, tmp_path):
    """A recipe whose adapter answers from fixed strings instead of running vLLM."""
    from oellm.contrib.elliot_localization import adapter, metrics
    from oellm.contrib.elliot_localization._vendor import localization_parsing, run

    answers = {
        0: "[0, 0, 100, 100]",  # exact
        1: "[500, 500, 900, 900]",  # wrong place
        2: "no idea",  # unparsed
        3: "[0, 0, 100, 100]",  # exact
    }

    def create_adapter(config):
        def predict_batch(records, prompts, max_new_tokens):
            out = []
            for record in records:
                raw = answers[record["source_row"]]
                predictions = localization_parsing._parse(
                    raw, record, config["family"], 1000, 1000
                )
                out.append({"raw_response": raw, "predictions": predictions})
            return out

        return {"name": config["name"], "predict_batch": predict_batch}

    module = types.ModuleType("_fake_localization_adapter")
    module.create_adapter = create_adapter
    monkeypatch.setitem(sys.modules, "_fake_localization_adapter", module)
    monkeypatch.setitem(run.ADAPTER_MODULES, "fake", "_fake_localization_adapter")
    monkeypatch.setitem(
        adapter.RECIPES,
        "fake",
        {"adapter": "fake", "prompt_family": "qwen", "config": {"family": "qwen"}},
    )
    if not _have_rex_scorer_deps():
        monkeypatch.setattr(
            metrics, "rex_score", lambda path, coco_gt=None: {"F1@mean": 0.5}
        )

    evaldata = tmp_path / "EvalData"
    ann = evaldata / "_annotations/box_eval/RefCOCOg_val.jsonl"
    ann.parent.mkdir(parents=True)
    (evaldata / "coco/train2014").mkdir(parents=True)
    with ann.open("w") as handle:
        for i in range(4):
            (evaldata / f"coco/train2014/{i}.jpg").write_bytes(b"")
            handle.write(
                json.dumps(
                    {
                        "image_path": f"coco/train2014/{i}.jpg",
                        "gt": {f"object {i}": [[0.0, 0.0, 100.0, 100.0]]},
                        "categories": [f"object {i}"],
                        "dataset_name": "RefCOCOg_val",
                        "task_name": "referring_object_detection",
                    }
                )
                + "\n"
            )
    return {"ELLIOT_LOC_EVALDATA_DIR": str(evaldata)}


def _have_rex_scorer_deps():
    try:
        import pycocotools  # noqa: F401
        import shapely  # noqa: F401
        import tqdm  # noqa: F401
    except ImportError:
        return False
    return True


class TestRunEndToEnd:
    def _run(self, env, out):
        from oellm.contrib.elliot_localization import suite

        suite.run(
            model_path="/models/stub",
            task=TASK_VAL,
            n_shot=0,
            output_path=out,
            model_flags="fake",
            env=env,
        )
        return json.loads(out.read_text())

    def test_writes_results_and_keeps_every_artifact(self, fake_model, tmp_path):
        out = tmp_path / "run" / "abc.json"
        data = self._run(fake_model, out)

        metrics = data["results"][TASK_VAL]
        assert metrics["Acc@IoU0.5"] == 0.5
        assert metrics["parse_rate"] == 0.75
        assert metrics["error_rate"] == 0.0
        assert data["configs"][TASK_VAL] == {"num_fewshot": 0}
        info = data["elliot_localization"]
        assert info["recipe"] == "fake"
        assert info["settings"] == {
            "batch_size": 64,
            "max_new_tokens": 4096,
            "retry_max_new_tokens": 0,
            "limit": 0,
        }

        artifacts = Path(info["artifacts"])
        predictions = [
            json.loads(line)
            for line in (artifacts / "predictions.jsonl").read_text().splitlines()
        ]
        assert [p["raw_response"] for p in predictions][:3] == [
            "[0, 0, 100, 100]",
            "[500, 500, 900, 900]",
            "no idea",
        ]
        assert predictions[0]["prompt"].startswith('Locate "object 0".')
        scores = json.loads((artifacts / "scores.json").read_text())
        assert scores["datasets"]["box/RefCOCOg_val"]["metrics"]["Acc@IoU0.5"] == 0.5

    def test_limit_is_honoured_and_recorded(self, fake_model, tmp_path):
        data = self._run({**fake_model, "LIMIT": "2"}, tmp_path / "abc.json")
        assert data["elliot_localization"]["diagnostics"]["samples"] == 2
        assert data["config"] == {"limit": 2}

    def test_results_round_trip_through_the_collector(self, fake_model, tmp_path):
        import csv

        from oellm.results import collect_results

        run_dir = tmp_path / "run"
        self._run(fake_model, run_dir / "results" / "abc.json")
        out_csv = run_dir / "eval.csv"
        collect_results(str(run_dir), str(out_csv))
        rows = list(csv.DictReader(open(out_csv)))
        assert [(r["task"], r["metric_name"]) for r in rows] == [(TASK_VAL, "Acc@IoU0.5")]
        assert float(rows[0]["performance"]) == pytest.approx(0.5)


class TestSharding:
    @pytest.mark.parametrize(
        ("env", "tp", "groups"),
        [
            ({}, 1, [["0"]]),
            ({"GPUS_PER_NODE": "4"}, 1, [["0"], ["1"], ["2"], ["3"]]),
            ({"CUDA_VISIBLE_DEVICES": "2,3", "GPUS_PER_NODE": "4"}, 1, [["2"], ["3"]]),
            ({"GPUS_PER_NODE": "4"}, 2, [["0", "1"], ["2", "3"]]),
            ({"GPUS_PER_NODE": "3"}, 2, [["0", "1"]]),
        ],
    )
    def test_one_engine_per_gpu_group(self, env, tp, groups):
        from oellm.contrib.elliot_localization.runner import shard_plan

        assert shard_plan(env, {"tensor_parallel_size": tp}) == groups

    def test_too_few_gpus_for_the_model_is_refused(self):
        from oellm.contrib.elliot_localization.runner import shard_plan

        with pytest.raises(ValueError, match="tensor_parallel_size=2"):
            shard_plan({"GPUS_PER_NODE": "1"}, {"tensor_parallel_size": 2})

    @pytest.fixture
    def in_process_workers(self, monkeypatch):
        """Run each shard synchronously in this process instead of a subprocess."""
        from oellm.contrib.elliot_localization import runner, shard_worker

        started = []

        class Done:
            def __init__(self, code):
                self.code = code

            def wait(self):
                return self.code

        def start(args_path, gpu_ids, log, env):
            started.append(gpu_ids)
            try:
                shard_worker.main([str(args_path)])
            except Exception as error:  # noqa: BLE001
                log.write_text(f"{type(error).__name__}: {error}\n")
                return Done(1)
            return Done(0)

        monkeypatch.setattr(runner, "start_worker", start)
        return started

    def test_four_shards_give_the_same_predictions_as_one(
        self, fake_model, in_process_workers, tmp_path
    ):
        from oellm.contrib.elliot_localization import suite

        def run(env, name):
            out = tmp_path / name / "r.json"
            suite.run(
                model_path="/m",
                task=TASK_VAL,
                n_shot=0,
                output_path=out,
                model_flags="fake",
                env=env,
            )
            data = json.loads(out.read_text())
            rows = (
                (suite.artifacts_dir(out) / "predictions.jsonl").read_text().splitlines()
            )
            return data, [json.loads(r) for r in rows]

        one, one_rows = run(fake_model, "one")
        four, four_rows = run({**fake_model, "GPUS_PER_NODE": "4"}, "four")

        assert in_process_workers == [["0"], ["1"], ["2"], ["3"]]
        assert four["results"] == one["results"]
        assert four["elliot_localization"]["gpu_groups"] == [["0"], ["1"], ["2"], ["3"]]
        strip = ("adapter_config_sha256",)
        assert [{k: v for k, v in r.items() if k not in strip} for r in four_rows] == [
            {k: v for k, v in r.items() if k not in strip} for r in one_rows
        ]
        art = suite.artifacts_dir(tmp_path / "four" / "r.json")
        assert sorted(p.name for p in art.glob("shard_*.jsonl")) == [
            f"shard_{i}.jsonl" for i in range(4)
        ]

    def test_a_failed_shard_fails_the_run(self, fake_model, in_process_workers, tmp_path):
        from oellm.contrib.elliot_localization import shard_worker, suite

        real = shard_worker.run_shard

        def flaky(args):
            if args["shard_index"] == 2:
                raise RuntimeError("CUDA out of memory")
            return real(args)

        with patch.object(shard_worker, "run_shard", flaky):
            with pytest.raises(RuntimeError, match="1 of 4 shards failed") as info:
                suite.run(
                    model_path="/m",
                    task=TASK_VAL,
                    n_shot=0,
                    output_path=tmp_path / "r.json",
                    model_flags="fake",
                    env={**fake_model, "GPUS_PER_NODE": "4"},
                )
        assert "CUDA out of memory" in str(info.value)
        assert not (tmp_path / "r.json").exists()


class TestResumeAcrossSchedules:
    """Each schedule writes to a new run folder; the work folder is shared."""

    def _run(self, env, out):
        from oellm.contrib.elliot_localization import suite

        suite.run(
            model_path="/m",
            task=TASK_VAL,
            n_shot=0,
            output_path=out,
            model_flags="fake",
            env=env,
        )
        return json.loads(out.read_text())

    def test_interrupted_job_resumes_in_the_next_schedule(self, fake_model, tmp_path):
        from oellm.contrib.elliot_localization._vendor import run

        env = {
            **fake_model,
            "EVAL_OUTPUT_DIR": str(tmp_path),
            "ELLIOT_LOC_BATCH_SIZE": "2",
        }
        calls = []
        real_run_batch = run.run_batch

        def counting(adapter, records, *args, **kwargs):
            calls.append([r["source_row"] for r in records])
            if len(calls) == 2 and kill["on"]:
                raise KeyboardInterrupt("job hit its time limit")
            return real_run_batch(adapter, records, *args, **kwargs)

        kill = {"on": True}
        with patch.object(run, "run_batch", counting):
            with pytest.raises(KeyboardInterrupt):
                self._run(env, tmp_path / "run1" / "r.json")
            assert calls == [[0, 1], [2, 3]]

            kill["on"] = False
            calls.clear()
            data = self._run(env, tmp_path / "run2" / "r.json")

        assert calls == [[2, 3]]  # rows 0-1 came from the first job
        assert data["results"][TASK_VAL]["Acc@IoU0.5"] == 0.5
        workdir = Path(data["elliot_localization"]["artifacts"])
        assert workdir.parent == tmp_path / "elliot_localization_work"
        assert workdir.name.startswith(f"{TASK_VAL}__m__fake__")

    def test_different_settings_get_a_different_work_folder(self, fake_model, tmp_path):
        env = {**fake_model, "EVAL_OUTPUT_DIR": str(tmp_path)}
        a = self._run(env, tmp_path / "a" / "r.json")
        b = self._run({**env, "LIMIT": "2"}, tmp_path / "b" / "r.json")
        assert (
            a["elliot_localization"]["artifacts"] != b["elliot_localization"]["artifacts"]
        )

    def test_second_job_on_the_same_evaluation_is_refused(self, fake_model, tmp_path):
        from oellm.contrib.elliot_localization import suite
        from oellm.contrib.elliot_localization._vendor import run

        env = {**fake_model, "EVAL_OUTPUT_DIR": str(tmp_path)}
        real = run.run

        def run_while_another_job_starts(args):
            with pytest.raises(RuntimeError, match="already running this evaluation"):
                self._run(env, tmp_path / "second" / "r.json")
            return real(args)

        with patch.object(run, "run", run_while_another_job_starts):
            self._run(env, tmp_path / "first" / "r.json")
        assert suite  # first job completed despite the refused second one


class TestParseResults:
    def test_claims_own_and_rejects_foreign(self):
        from oellm.contrib.elliot_localization import suite

        mine = {
            "model_name_or_path": "Qwen/Qwen3.5-2B",
            "results": {TASK_VAL: {"Acc@IoU0.5": 0.7, "F1@mean": 0.4}},
            "configs": {TASK_VAL: {"num_fewshot": 0}},
            "elliot_localization": {"recipe": "qwen35"},
        }
        assert suite.parse_results(mine) == (
            "Qwen/Qwen3.5-2B",
            TASK_VAL,
            0,
            {"Acc@IoU0.5": 0.7, "F1@mean": 0.4},
        )
        lmms = {"results": {"refcoco_bbox_rec_val": {"refcoco_ACC@0.5": 0.3}}}
        assert suite.parse_results(lmms) is None


class TestSchedule:
    def test_dry_run_routes_through_dispatch_with_the_recipe(self, tmp_path):
        import pandas as pd

        from oellm.main import schedule_evals

        with (
            patch("oellm.scheduler._load_cluster_env"),
            patch("oellm.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="Qwen/Qwen3.5-2B",
                task_groups="localization-refcocog",
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
            )

        (sbatch,) = tmp_path.glob("**/submit_evals.sbatch")
        assert "oellm.contrib.dispatch" in sbatch.read_text()
        (jobs,) = tmp_path.glob("**/jobs.csv")
        df = pd.read_csv(jobs)
        assert set(df["eval_suite"]) == {"elliot_localization:qwen35"}
        assert set(df["task_path"]) == {TASK_VAL, TASK_TEST}


class TestCocoLvis:
    """COCO/LVIS boxes: official AP by Rex-Omni's FastEvaluate."""

    def test_lvis_rows_are_named_after_their_file(self, tmp_path):
        from oellm.contrib.elliot_localization.benchmarks import get_benchmark
        from oellm.contrib.elliot_localization.data import build_records

        benchmark = get_benchmark("loc_box_lvis")
        path = tmp_path / benchmark.annotations
        path.parent.mkdir(parents=True)
        row = {
            "image_path": "coco/val2017/a.jpg",
            "categories": ["cat"],
            "gt": {"cat": [[0, 0, 1, 1]]},
            "dataset_name": "LVIS_fullval",
            "task_name": "common_object_detection",
        }
        path.write_text(json.dumps(row) + "\n")
        (record,) = build_records(benchmark, tmp_path, Path("/img"))
        assert record["dataset_name"] == record["benchmark_dataset"] == "LVIS"
        assert record["sample_id"] == "box:LVIS:000000"
        assert "missing_annotaitons/lvis_v1_val_with_filename2.json" in benchmark.files

    def test_official_ground_truth_is_found_for_boxes_only(self, tmp_path):
        from oellm.contrib.elliot_localization.metrics import official_gt_path

        images, repo = tmp_path / "images", tmp_path / "repo"
        (images / "coco").mkdir(parents=True)
        (images / "coco/instances_val2017.json").write_text("{}")
        (repo / "missing_annotaitons").mkdir(parents=True)
        (repo / "missing_annotaitons/lvis_v1_val_with_filename2.json").write_text("{}")
        roots = (images, repo)
        assert (
            official_gt_path("COCO", "box", roots)
            == images / "coco/instances_val2017.json"
        )
        assert official_gt_path("LVIS", "box", roots) == (
            repo / "missing_annotaitons/lvis_v1_val_with_filename2.json"
        )
        assert official_gt_path("COCO", "point", roots) is None
        assert official_gt_path("Dense200", "box", roots) is None
        with pytest.raises(FileNotFoundError):
            official_gt_path("COCO", "box", (repo,))

    def test_ground_truth_as_prediction_scores_one(self, tmp_path, monkeypatch):
        """The evaluator's own selftest: GT boxes as predictions give F1 = 1."""
        pytest.importorskip("setuptools")
        pytest.importorskip("pycocotools")
        pytest.importorskip("shapely")
        monkeypatch.setenv("ELLIOT_LOC_FASTEVAL_DIR", str(tmp_path / "build"))
        from oellm.contrib.elliot_localization import metrics

        gt = {
            "images": [
                {"id": 1, "file_name": "val2017/a.jpg", "width": 100, "height": 100},
                {"id": 2, "file_name": "val2017/b.jpg", "width": 100, "height": 100},
            ],
            "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "traffic_light"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10, 10, 30, 40],
                    "area": 1200,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 2,
                    "bbox": [50, 50, 20, 20],
                    "area": 400,
                    "iscrowd": 0,
                },
                {
                    "id": 3,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [0, 0, 60, 60],
                    "area": 3600,
                    "iscrowd": 0,
                },
            ],
        }
        gt_path = tmp_path / "instances.json"
        gt_path.write_text(json.dumps(gt))

        def row(name, boxes):
            return {
                "image_path": f"coco/val2017/{name}",
                "dataset_name": "COCO",
                "task_name": "common_object_detection",
                "benchmark_dataset": "COCO",
                "benchmark_family": "common_detection",
                "benchmark_protocol": "box",
                "categories": list(boxes),
                "gt": boxes,
                "predictions": boxes,
                "extracted_predictions": boxes,
                "status": "ok",
            }

        rows = [
            row(
                "a.jpg", {"cat": [[10, 10, 40, 50]], "traffic light": [[50, 50, 70, 70]]}
            ),
            row("b.jpg", {"cat": [[0, 0, 60, 60]]}),
        ]
        metrics_ = metrics.score_group(rows, tmp_path, gt_path)
        assert metrics_ == pytest.approx(
            {"F1@0.5": 1.0, "F1@0.95": 1.0, "F1@mean": 1.0}, abs=1e-9
        )

    def test_fastevaluate_is_built_once(self, tmp_path, monkeypatch):
        pytest.importorskip("setuptools")
        monkeypatch.setenv("ELLIOT_LOC_FASTEVAL_DIR", str(tmp_path))
        from oellm.contrib.elliot_localization import fastevaluate

        first = fastevaluate.load()
        (built,) = tmp_path.glob("*/fastevaluate*")
        stamp = built.stat().st_mtime_ns
        second = fastevaluate.load()
        assert built.stat().st_mtime_ns == stamp
        assert callable(first.evaluate) and callable(second.evaluate)


class TestExtraBenchmarks:
    """RefCOCO/RefCOCO+, ODinW13 and RefSpatialBench, as the evaluator's
    extra-benchmark builder makes them."""

    def test_refcoco_images_come_from_the_splits_parquet(self):
        from oellm.contrib.elliot_localization.task import TASKS

        (task,) = [t for t in TASKS if t.name == "loc_box_refcocoplus_testa"]
        repos = [(f["repo_id"], f["patterns"]) for f in task.hf_dataset_files]
        assert repos[0][0] == "jxu124/refcocoplus"
        assert repos[1] == ("lmms-lab/RefCOCOplus", ["data/testA-*.parquet"])

    def test_coco_images_are_written_unchanged_under_their_coco_name(self, tmp_path):
        pa = pytest.importorskip("pyarrow")
        import pyarrow.parquet as pq

        from oellm.contrib.elliot_localization.data import materialize_coco_images_once

        rows = [
            {"file_name": "COCO_train2014_000000000009_11.jpg", "image": {"bytes": b"a"}},
            {"file_name": "COCO_train2014_000000000009_12.jpg", "image": {"bytes": b"a"}},
            {"file_name": "COCO_train2014_000000000025_13.jpg", "image": {"bytes": b"b"}},
        ]
        parquet = tmp_path / "testA-0.parquet"
        pq.write_table(pa.Table.from_pylist(rows), parquet)
        materialize_coco_images_once(parquet, tmp_path / "img")
        folder = tmp_path / "img/coco/train2014"
        assert sorted(p.name for p in folder.iterdir()) == [
            "COCO_train2014_000000000009.jpg",
            "COCO_train2014_000000000025.jpg",
        ]
        assert (folder / "COCO_train2014_000000000025.jpg").read_bytes() == b"b"

    def test_refcoco_one_query_per_sentence_of_the_split(self, tmp_path):
        pa = pytest.importorskip("pyarrow")
        import pyarrow.parquet as pq

        from oellm.contrib.elliot_localization.benchmarks import get_benchmark
        from oellm.contrib.elliot_localization.data import build_records

        def ref(split, ann_id, sents):
            return {
                "split": split,
                "ann_id": ann_id,
                "image_id": 7,
                "raw_anns": json.dumps({"id": ann_id, "bbox": [10, 20, 30, 40]}),
                "raw_image_info": json.dumps(
                    {"id": 7, "file_name": "COCO_train2014_7.jpg"}
                ),
                "sentences": [{"sent": t, "sent_id": i} for i, t in sents],
            }

        (tmp_path / "data").mkdir()
        rows = [
            ref("testA", 1, [(11, "left man"), (12, "man on left")]),
            ref("val", 2, [(13, "x")]),
        ]
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data/test-0.parquet")
        records = build_records(
            get_benchmark("loc_box_refcoco_testa"), tmp_path, Path("/img")
        )
        assert [r["sample_id"] for r in records] == [
            "box:RefCOCO_testA:11",
            "box:RefCOCO_testA:12",
        ]
        first = records[0]
        assert first["gt"] == {"left man": [[10, 20, 40, 60]]}
        assert first["categories"] == ["left man"] and first["task_name"] == "referring"
        assert first["evaluation"] == {"metric": "referring_accuracy"}
        assert first["image_file"] == "/img/coco/train2014/COCO_train2014_7.jpg"

    def test_odinw_images_and_ground_truth_are_written_once(self, tmp_path):
        pa = pytest.importorskip("pyarrow")
        import io

        import pyarrow.parquet as pq
        from PIL import Image

        from oellm.contrib.elliot_localization.benchmarks import get_benchmark
        from oellm.contrib.elliot_localization.data import (
            build_records,
            materialize_odinw_once,
        )

        def png():
            out = io.BytesIO()
            Image.new("RGB", (64, 48)).save(out, format="PNG")
            return out.getvalue()

        rows = []
        for name in ODINW_DATASETS:
            for k in range(2):
                rows.append(
                    {
                        "dataset_name": name,
                        "image": {"bytes": png(), "path": None},
                        "categories": ["cat", "dog"],
                        "bboxes": [[1.0, 2.0, 11.0, 22.0]] if k == 0 else [],
                        "labels": ["dog"] if k == 0 else [],
                    }
                )
        parquet = tmp_path / "data/test-00000-of-00001.parquet"
        parquet.parent.mkdir()
        pq.write_table(pa.Table.from_pylist(rows), parquet)
        root = tmp_path / "images"
        materialize_odinw_once(parquet, root)
        stamp = root / ".materialized_test-00000-of-00001.parquet"
        written = stamp.stat().st_mtime_ns
        materialize_odinw_once(parquet, root)
        assert stamp.stat().st_mtime_ns == written
        gt = json.loads((root / "odinw13/Raccoon.coco.json").read_text())
        assert gt["categories"] == [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
        assert [i["id"] for i in gt["images"]] == [1, 2]
        assert gt["annotations"] == [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 2,
                "bbox": [1.0, 2.0, 10.0, 20.0],
                "area": 200.0,
                "iscrowd": 0,
            }
        ]
        records = build_records(get_benchmark("loc_box_odinw13_raccoon"), tmp_path, root)
        assert [r["sample_id"] for r in records] == [
            "box:ODinW13_Raccoon:1",
            "box:ODinW13_Raccoon:2",
        ]
        assert records[0]["categories"] == ["cat", "dog"]  # absent categories asked too
        assert records[0]["gt"] == {"dog": [[1.0, 2.0, 11.0, 22.0]]}
        assert records[1]["gt"] == {}
        assert records[0]["evaluation"] == {
            "metric": "coco_ap",
            "image_id": 1,
            "coco_gt": str(root / "odinw13/Raccoon.coco.json"),
        }
        assert Path(records[1]["image_file"]).is_file()

    def test_refspatial_question_and_mask(self, tmp_path):
        pytest.importorskip("pycocotools")
        from PIL import Image

        from oellm.contrib.elliot_localization.benchmarks import get_benchmark
        from oellm.contrib.elliot_localization.data import build_records

        root = tmp_path / "Location"
        (root / "image").mkdir(parents=True)
        (root / "mask").mkdir()
        Image.new("RGB", (8, 6)).save(root / "image/0.png")
        mask = Image.new("L", (8, 6))
        mask.putpixel((2, 3), 255)
        mask.save(root / "mask/0.png")
        item = {
            "id": "0",
            "object": "the cup",
            "prompt": "Point to the cup left of the plate.",
            "rgb_path": "image/0.png",
            "mask_path": "mask/0.png",
            "step": "2",
        }
        (root / "question.json").write_text(json.dumps([item]))
        (record,) = build_records(
            get_benchmark("loc_point_refspatial_location"), tmp_path, tmp_path
        )
        assert record["sample_id"] == "point:RefSpatialBench_Location:0"
        assert record["evaluation"] == {
            "metric": "refspatial_accuracy",
            "question": "Point to the cup left of the plate.",
            "reasoning_step": "2",
        }
        ((rle,),) = record["gt"].values()
        assert rle["size"] == [6, 8] and isinstance(rle["counts"], str)

    def test_scores_follow_each_benchmarks_scorers(self, tmp_path):
        pytest.importorskip("pycocotools")
        import numpy as np
        from pycocotools import mask as mask_utils

        from oellm.contrib.elliot_localization import metrics

        # RefCOCO names accuracy_at_iou05 only; RefCOCOg adds Rex-Omni's F1.
        refcoco = [
            dict(
                _row("a", [0.0, 0.0, 10.0, 10.0]),
                dataset_name="RefCOCO_val",
                benchmark_dataset="RefCOCO_val",
                evaluation={"metric": "referring_accuracy"},
            )
        ]
        assert metrics.score_group(refcoco, tmp_path) == {"Acc@IoU0.5": 1.0}

        m = np.zeros((6, 8), dtype=np.uint8, order="F")
        m[3, 2] = 1
        rle = mask_utils.encode(m)
        rle["counts"] = rle["counts"].decode("ascii")
        spatial = {
            "benchmark_protocol": "point",
            "benchmark_dataset": "RefSpatialBench_Location",
            "evaluation": {"metric": "refspatial_accuracy"},
            "gt": {"the cup": [rle]},
            "status": "ok",
        }
        rows = [
            dict(spatial, predictions={"the cup": [[2.5, 3.5]]}),
            dict(spatial, predictions={"the cup": [[2.5, 3.5], [0.0, 0.0]]}),
            dict(spatial, predictions={}),
        ]
        assert metrics.score_group(rows, tmp_path) == {"accuracy": 0.5, "n": 3}

        gt = {
            "images": [{"id": 1, "file_name": "a", "width": 50, "height": 50}],
            "categories": [{"id": 1, "name": "dog"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [1, 2, 10, 20],
                    "area": 200,
                    "iscrowd": 0,
                }
            ],
        }
        (tmp_path / "gt.json").write_text(json.dumps(gt))
        odinw = [
            {
                "benchmark_protocol": "box",
                "benchmark_dataset": "ODinW13_Raccoon",
                "evaluation": {
                    "metric": "coco_ap",
                    "image_id": 1,
                    "coco_gt": str(tmp_path / "gt.json"),
                },
                "gt": {"dog": [[1, 2, 11, 22]]},
                "predictions": {"dog": [[1, 2, 11, 22]], "cow": [[0, 0, 1, 1]]},
                "status": "ok",
            }
        ]
        scores = metrics.score_group(odinw, tmp_path)
        assert (
            scores["mAP"] == pytest.approx(1.0) and scores["unknown_label_targets"] == 1
        )
        assert metrics.primary_metric("box", scores) == scores["mAP"]


class TestOcrRecords:
    """OCR queries as the evaluator's full-suite manifest builder makes them."""

    def test_ten_transcriptions_per_query(self, tmp_path):
        from oellm.contrib.elliot_localization.benchmarks import get_benchmark
        from oellm.contrib.elliot_localization.data import build_records

        benchmark = get_benchmark("loc_ocr_sroie")
        gt = {f"line {i}": [[i, i, i + 1, i + 1]] for i in range(23)}
        gt["empty"] = []
        rows = [
            {
                "image_path": "sroie/a.jpg",
                "dataset_name": "SROIE",
                "gt": gt,
                "predict": {"x": [[0, 0, 1, 1]]},
                "task_name": "common_object_detection",
                "categories": ["text line"],
            },
            {  # one transcription without boxes: its only query is skipped
                "image_path": "sroie/b.jpg",
                "dataset_name": "SROIE",
                "gt": {"empty": []},
                "task_name": "common_object_detection",
                "categories": ["text line"],
            },
        ]
        path = tmp_path / benchmark.annotations
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        records = build_records(benchmark, tmp_path, Path("/img"))
        assert [r["sample_id"] for r in records] == [
            "box:SROIE:000000:q0000",
            "box:SROIE:000000:q0001",
            "box:SROIE:000000:q0002",
        ]
        assert [len(r["categories"]) for r in records] == [10, 10, 4]
        assert records[2]["categories"] == ["line 20", "line 21", "line 22", "empty"]
        assert records[0]["gt"] == {f"line {i}": gt[f"line {i}"] for i in range(10)}
        assert [r["target_count"] for r in records] == [10, 10, 3]
        assert all("predict" not in r for r in records)
        assert records[0]["benchmark_family"] == "ocr_localization"

    def test_prompt_lists_the_transcriptions(self, tmp_path):
        from oellm.contrib.elliot_localization._vendor import tasks

        record = {
            "dataset_name": "SROIE",
            "benchmark_family": "ocr_localization",
            "benchmark_protocol": "box",
            "categories": ["TOTAL", "CASH"],
        }
        assert tasks.build_prompt_for_entry(record, "qwen") == (
            'Locate every instance of these text items: ["TOTAL", "CASH"]. '
            "Return a JSON list with bbox_2d and label for each box. "
            "Use coordinates from 0 to 1000 and the exact text as label."
        )


class TestPointRecords:
    """Point queries as the evaluator's full-suite manifest builder makes them."""

    def _build(self, tmp_path, rows):
        from oellm.contrib.elliot_localization.benchmarks import get_benchmark
        from oellm.contrib.elliot_localization.data import build_records

        benchmark = get_benchmark("loc_point_visdrone")
        path = tmp_path / benchmark.annotations
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return build_records(benchmark, tmp_path, Path("/img"))

    def test_one_query_per_mask_category(self, tmp_path):
        mask = {"size": [4, 4], "counts": "abc"}
        rows = [
            {
                "image_path": "visdrone/a.jpg",
                "categories": ["car", "person"],
                "gt": {"car": [[0, 0, 1, 1]], "person": [[1, 1, 2, 2]]},
                "gt_mask": {"car": [mask, mask], "person": [mask], "bus": []},
                "dataset_name": "VisDrone",
                "task_name": "pointing",
            },
            {  # no masks: skipped, as in the evaluator
                "image_path": "visdrone/b.jpg",
                "categories": ["car"],
                "gt": {"car": [[0, 0, 1, 1]]},
                "gt_mask": {},
                "dataset_name": "VisDrone",
                "task_name": "pointing",
            },
        ]
        records = self._build(tmp_path, rows)
        assert [r["sample_id"] for r in records] == [
            "point:VisDrone:000000:q0000",
            "point:VisDrone:000000:q0001",
        ]
        car, person = records
        assert car["categories"] == ["car"]
        assert car["gt"] == car["gt_mask"] == {"car": [mask, mask]}
        assert car["target_count"] == 2 and car["source_row"] == 0
        assert person["gt"] == {"person": [mask]} and person["target_count"] == 1
        assert car["benchmark_protocol"] == "point"
        assert car["benchmark_family"] == "pointing"
        assert car["image_file"] == "/img/visdrone/a.jpg"
