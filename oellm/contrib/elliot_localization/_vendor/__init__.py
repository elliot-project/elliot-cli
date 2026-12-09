"""Code copied from the Elliot localization evaluator. Do not edit or reformat.

Source: https://github.com/oshapio/elliot-localization-eval at commit
``5ba66e30e1b217a90aa37513891ca87bcfa83d10``.

Every file here is byte-identical to its source except for the substitutions
listed in ``SOURCES`` below: import lines, which make the copies import each
other instead of relying on ``sys.path``, and the Rex-Omni path of
``baseline_vllm.py``, which no recipe uses. ``tests/test_elliot_localization.py``
undoes exactly those substitutions and checks the SHA-256 of the source file,
so any other change fails the tests. The directory is excluded from ruff in
``pyproject.toml`` for the same reason.

``other_metric.py`` is itself a verbatim copy of Rex-Omni's scorer
(IDEA-Research/Rex-Omni at ``6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e``,
``evaluation/metrics/other_metric.py``).

Licenses: the evaluator is under the Apache License 2.0
(``LICENSE-elliot-localization-eval``). Rex-Omni code, ``other_metric.py``
and the Rex-Omni prompt templates in ``tasks.py``, is under the IDEA License
1.0 (``LICENSE-Rex-Omni``), which permits non-commercial research use only.
Each file starts with an attribution header (``attribution`` below), which the
tests check and strip before comparing the file with its source.
"""

SOURCE_REPO = "https://github.com/oshapio/elliot-localization-eval"
SOURCE_COMMIT = "5ba66e30e1b217a90aa37513891ca87bcfa83d10"
REX_OMNI_REPO = "https://github.com/IDEA-Research/Rex-Omni"
REX_OMNI_COMMIT = "6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e"
REX_OMNI_NOTICE = (
    "Rex-Omni is licensed under the IDEA License 1.0, "
    "Copyright (c) IDEA. All Rights Reserved."
)


def attribution(name: str) -> str:
    """The header every vendored file starts with."""
    path = SOURCES[name][0]
    if name == "other_metric.py":
        lines = [
            f"# Copied from {REX_OMNI_REPO}",
            f"# at {REX_OMNI_COMMIT},",
            "# evaluation/metrics/other_metric.py, by way of",
            f"# {SOURCE_REPO} at {SOURCE_COMMIT},",
            f"# {path}.",
            f"# {REX_OMNI_NOTICE}",
            "# Non-commercial research use only; see LICENSE-Rex-Omni in this directory.",
        ]
    else:
        lines = [
            f"# Copied from {SOURCE_REPO}",
            f"# at {SOURCE_COMMIT},",
            f"# {path}.",
            "# Licensed under the Apache License 2.0; see LICENSE-elliot-localization-eval",
            "# in this directory. Changed lines are listed in SOURCES in __init__.py.",
        ]
        if name == "tasks.py":
            lines += [
                "# The Rex-Omni prompt templates below come from Rex-Omni.",
                f"# {REX_OMNI_NOTICE}",
                "# Non-commercial research use only; see LICENSE-Rex-Omni in this directory.",
            ]
    return "\n".join(lines) + "\n\n"

# vendored file -> (path in the source repo, source SHA-256, [(original, replacement)])
SOURCES = {
    "tasks.py": (
        "evals_localization/tasks.py",
        "e73582f53f31bd628209d7b2c853a190167bb215b17fee8579b7a9bcae039450",
        [],
    ),
    "localization_parsing.py": (
        "evals_localization/localization_parsing.py",
        "70674cc003c926d36a2c89927f532bae89f9804a4fd09e1e1a47ae41b1d72094",
        [("import tasks as T\n", "from . import tasks as T\n")],
    ),
    "other_metric.py": (
        "evals_localization/vendor/rex_omni/metrics/other_metric.py",
        "da1474743b6c7c090b7a68eeaddb5b988952273c7cdc1790a6f5bf0fa0877dbb",
        [],
    ),
    "run.py": (
        "evaluator/run.py",
        "2bbd07e315d1cba20bcfcac43f66ca9191fd10f81147a9499ee19686a3dd8d4a",
        [
            (
                '    eval_root = Path(__file__).resolve().parents[1] / "evals_localization"\n'
                "    if str(eval_root) not in sys.path:\n"
                "        sys.path.insert(0, str(eval_root))\n"
                "    import tasks\n",
                "    from . import tasks\n",
            ),
            (
                '    "baseline_vllm": "adapters.baselines.baseline_vllm",\n',
                '    "baseline_vllm": "oellm.contrib.elliot_localization._vendor.baseline_vllm",\n',
            ),
        ],
    ),
    "baseline_vllm.py": (
        "evaluator/adapters/baselines/baseline_vllm.py",
        "f04e75459d44c173538994e141dc860c98459d28fd48553aa06548979ba04179",
        # Import lines, plus the Rex-Omni path (no recipe uses it yet): it put
        # Rex's own code on sys.path and pinned Rex tokenizer ids.
        [
            (
                '"""Stock vLLM Qwen3.5 and Rex-Omni, using the existing benchmark parsers."""\n',
                '"""Stock vLLM Qwen3.5, using the existing benchmark parsers."""\n',
            ),
            (
                (
                    'import sys\n'
                    'from pathlib import Path\n'
                    '\n'
                    'from PIL import Image\n'
                ),
                'from PIL import Image\n',
            ),
            (
                (
                    '    root = Path(__file__).resolve().parents[3] / "evals_localization"\n'
                    '    sys.path.insert(0, str(root))\n'
                    '    from localization_parsing import _parse\n'
                ),
                '    from .localization_parsing import _parse\n',
            ),
            (
                (
                    '    if family not in ("qwen", "rex-omni"):\n'
                    '        raise ValueError(f"Unsupported stock baseline: {family}")\n'
                ),
                (
                    '    if family != "qwen":\n'
                    '        raise ValueError(f"Unsupported stock baseline: {family}")\n'
                ),
            ),
            (
                (
                    '    processor = AutoProcessor.from_pretrained(processor_path, **processor_kwargs)\n'
                    '    if family == "rex-omni":\n'
                    '        sys.path.insert(0, str(root / "vendor/rex_omni"))\n'
                    '        from inference_text_prompt import DEFAULT_PROMPT, parse_prediction\n'
                    "        # Fail before allocating GPUs if Transformers has shifted Rex's IDs.\n"
                    '        for token, expected in (("<0>", 150643), ("<999>", 151642), ("<|im_end|>", 151645)):\n'
                    '            actual = processor.tokenizer.convert_tokens_to_ids(token)\n'
                    '            if actual != expected:\n'
                    '                raise ValueError(f"Rex tokenizer: {token}={actual}, expected {expected}")\n'
                ),
                '    processor = AutoProcessor.from_pretrained(processor_path, **processor_kwargs)\n',
            ),
            (
                (
                    '                if family == "rex-omni":\n'
                    '                    messages.insert(0, {"role": "system", "content": DEFAULT_PROMPT})\n'
                    '                text = processor'
                ),
                '                text = processor',
            ),
            (
                (
                    '                if family == "rex-omni":\n'
                    '                    predictions = parse_prediction(raw, image.width, image.height,\n'
                    '                                                   image.height, image.width, "xyxy",\n'
                    '                                                   record.get("task_name"))\n'
                    '                else:\n'
                    '                    predictions = _parse(raw.split("</think>")[-1], record, family,\n'
                    '                                         image.width, image.height)\n'
                ),
                (
                    '                predictions = _parse(raw.split("</think>")[-1], record, family,\n'
                    '                                     image.width, image.height)\n'
                ),
            ),
        ],
    ),
}
