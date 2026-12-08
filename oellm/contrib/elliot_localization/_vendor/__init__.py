"""Code copied from the Elliot localization evaluator. Do not edit or reformat.

Source: https://github.com/oshapio/elliot-localization-eval at commit
``5ba66e30e1b217a90aa37513891ca87bcfa83d10``.

Every file here is byte-identical to its source except for the import lines
listed in ``SOURCES`` below, which only make the copies import each other
instead of relying on ``sys.path``. ``tests/test_elliot_localization.py``
undoes exactly those substitutions and checks the SHA-256 of the source file,
so any other change fails the tests. The directory is excluded from ruff in
``pyproject.toml`` for the same reason.

``other_metric.py`` is itself a verbatim copy of Rex-Omni's scorer
(IDEA-Research/Rex-Omni at ``6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e``,
``evaluation/metrics/other_metric.py``).
"""

SOURCE_REPO = "https://github.com/oshapio/elliot-localization-eval"
SOURCE_COMMIT = "5ba66e30e1b217a90aa37513891ca87bcfa83d10"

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
        [
            (
                "    sys.path.insert(0, str(root))\n"
                "    from localization_parsing import _parse\n",
                "    from .localization_parsing import _parse\n",
            ),
        ],
    ),
}
