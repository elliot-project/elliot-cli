"""PolyMath's judge must accept the same answers with antlr 4.11 and 4.13."""

import importlib.util
from importlib.resources import files

import pytest

# The scorer's packages come with the `text` extra, not with `dev`.
pytest.importorskip("latex2sympy2_extended")
pytest.importorskip("word2number")


@pytest.fixture(scope="module")
def math_equal():
    path = (
        files("elliot_eval.resources") / "custom_lm_eval_tasks" / "polymath" / "utils.py"
    )
    spec = importlib.util.spec_from_file_location("polymath_utils", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.math_equal


@pytest.mark.parametrize(
    ("answer", "gold", "equal"),
    [
        ("2^8", "256", True),
        ("4^50", "2^{100}", True),
        ("n(n+1)/2", r"\frac{n(n+1)}{2}", True),
        (r"\dfrac{1}{2}", r"\frac{1}{2}", True),
        ("2^8", "10", False),  # what Python makes of 2^8
    ],
)
def test_judge_reads_latex(math_equal, answer, gold, equal):
    assert math_equal(answer, gold) is equal
