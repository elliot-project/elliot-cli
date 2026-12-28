"""ODinW13: 13 small detection datasets, each scored with COCO AP where every
detection's confidence is 1 (scorers.fixed_confidence_ap). The ODinW13 score is
the plain mean of the 13 datasets' mAP."""
from ..kinds import detection
from ..scorers import fixed_confidence_ap

from .base import Benchmark, Protocol


class ODinW13(Benchmark):
    names = (
        "ODinW13_AerialMaritimeDrone",
        "ODinW13_Aquarium",
        "ODinW13_CottontailRabbits",
        "ODinW13_EgoHands",
        "ODinW13_NorthAmericaMushrooms",
        "ODinW13_Packages",
        "ODinW13_PascalVOC",
        "ODinW13_Raccoon",
        "ODinW13_ShellfishOpenImages",
        "ODinW13_VehiclesOpenImages",
        "ODinW13_pistols",
        "ODinW13_pothole",
        "ODinW13_thermalDogsAndPeople",
    )
    box = Protocol(detection, fixed_confidence_ap)

    def summary(self, results):
        """Mean mAP over the 13 datasets, once all 13 are scored."""
        if len(results) != len(self.names):
            return {}
        mAPs = [result["metrics"]["mAP"] for result in results.values()]
        return {"ODinW13": {
            "metric": "mean_dataset_mAP",
            "datasets": len(mAPs),
            "score": sum(mAPs) / len(mAPs),
        }}
