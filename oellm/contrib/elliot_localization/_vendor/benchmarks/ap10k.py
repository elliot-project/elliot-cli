"""AP-10K animal keypoints. Not in the fixed suite."""
from ..kinds import keypoint
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class AP10K(Benchmark):
    names = ("ap10k",)
    box = Protocol(keypoint, rex_f1)
