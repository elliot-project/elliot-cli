"""M6Doc document layout regions (Rex-Omni box_eval). Its rows' task_name,
referring_object_detection, makes the Rex-Omni scorer match boxes label-agnostic;
the question is plain detection."""
from ..kinds import detection
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class M6Doc(Benchmark):
    names = ("M6Doc",)
    box = Protocol(detection, rex_f1)
