"""FSCD test: find objects like the reference boxes. Not in the fixed suite."""
from ..kinds import visual_prompting
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class FSCD(Benchmark):
    names = ("FSCD_test",)
    box = Protocol(visual_prompting, rex_f1)
