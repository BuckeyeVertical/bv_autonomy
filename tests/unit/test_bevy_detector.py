import pytest

from bv_autonomy.components.camera.bevy_camera import BevyFrame
from bv_autonomy.components.detector import BevyDetector

PERSON, TENT = (10.0, 20.0, 30.0, 40.0), (50.0, 50.0, 60.0, 70.0)


@pytest.fixture
def bevy_frame(frame):
    def build(targets):
        return BevyFrame(frame.image, frame.time, frame.pose, frame.intrinsics, frame.sequence, targets)

    return build


async def test_it_finds_only_the_wanted_targets_where_bevy_says_they_are(bevy_frame):
    detector = BevyDetector(["person"])
    await detector.start()
    seen = bevy_frame([("person", PERSON), ("tent", TENT)])
    assert [(d.label, d.box) for d in await detector.detect(seen)] == [("person", PERSON)]
    assert await detector.detect(bevy_frame([])) == []


async def test_it_can_miss_targets_and_report_false_ones(bevy_frame):
    detector = BevyDetector(["person"], miss_rate=1.0, false_rate=1.0, seed=1)
    await detector.start()
    found = await detector.detect(bevy_frame([("person", PERSON)]))
    assert len(found) == 1 and found[0].box != PERSON


async def test_frames_without_target_boxes_are_an_error_instead_of_finding_nothing(bevy_frame, frame):
    detector = BevyDetector()
    await detector.start()
    for unmarked in (frame, bevy_frame(None)):
        with pytest.raises(RuntimeError, match="bv_bevy"):
            await detector.detect(unmarked)
