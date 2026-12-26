"""DocLayNet document layout regions (Rex-Omni box_eval)."""
from ..kinds import detection
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class DocLayNet(Benchmark):
    names = ("DocLayNet",)
    box = Protocol(detection, rex_f1)
