"""HumanRef (Rex-Omni box_eval and point_eval): one description can match several
people, so its box questions ask for every matching person and every box counts."""
from ..kinds import pointing, referring_people
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class HumanRef(Benchmark):
    names = ("HumanRef",)
    box = Protocol(referring_people, rex_f1)
    point = Protocol(pointing, rex_f1)
