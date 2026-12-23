from bv_autonomy.components.detector import BevyDetector, DfineDetector, LtdetrDetector, TensorrtDetector
from bv_autonomy.missions.suas2027.suas2027 import HIKER

THRESHOLD = 0.5

FAKE_DETECT_S = 0.276
FAKE_MISS_RATE = 0.2
FAKE_FALSE_RATE = 0.2


def fake() -> BevyDetector:
    """Returns a detector that gets the hiker's box from Bevy, as slow as the TensorRT engine on the Jetson."""
    return BevyDetector([HIKER], miss_rate=FAKE_MISS_RATE, false_rate=FAKE_FALSE_RATE, false_label=HIKER,
                        detect_s=FAKE_DETECT_S)


DETECTORS = {
    "fake": fake,
    "ltdetr": lambda: LtdetrDetector(thresholds={HIKER: THRESHOLD}),
    "dfine": lambda: DfineDetector(labels=[HIKER], threshold=THRESHOLD),
    "tensorrt": lambda: TensorrtDetector(labels=[HIKER], threshold=THRESHOLD),
}
