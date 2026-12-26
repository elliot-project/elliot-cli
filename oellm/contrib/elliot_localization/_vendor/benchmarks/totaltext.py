"""TotalText text localization (Rex-Omni box_eval): boxes for supplied transcriptions,
at most ten per question."""
from ..kinds import ocr
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class TotalText(Benchmark):
    names = ("TotalText",)
    box = Protocol(ocr, rex_f1)
