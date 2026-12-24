import asyncio
import math
import queue
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import pytest_asyncio
from bv_link.meta import (
    ATTITUDE_HELD, GIMBAL_HELD, NO_ATTITUDE, NO_GIMBAL, NO_POSITION, POSITION_HELD, FrameMeta,
)

from bv_autonomy.components.camera import link_camera
from bv_autonomy.components.camera.link_camera import LinkCamera
from bv_autonomy.types import Intrinsics, Received, Waypoint

LENS = Intrinsics(width=16, height=12, fx=20, fy=20, cx=8, cy=6, dist=np.zeros(5))
FACING_EAST = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))


def stamp(sequence=1, **changes):
    meta = FrameMeta(frame_seq=sequence, t_exposure_us=1_500_000, lat_deg=36.5, lon_deg=-96.25, alt_msl_m=300.0,
                     alt_rel_m=61.0, q_vehicle=FACING_EAST, q_gimbal=(1.0, 0.0, 0.0, 0.0), gimbal_flags=0, status=0)
    return replace(meta, **changes)


class StandInReceiver:
    """Stands in for bv_link's receiver, handing over each picture a test sends and then its frame, until it's
    stopped.
    """

    def __init__(self, on_picture):
        self.started = self.stopped = False
        self._on_picture = on_picture
        self.bytes = 0
        self._frames = queue.Queue()

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        self._frames.put(None)

    def frames(self):
        return iter(self._frames.get, None)

    def waiting(self):
        return not self._frames.empty()

    def send(self, meta, width=16, height=12, pts=0, picture=b""):
        self._on_picture(picture, pts)
        self.decode(meta, width, height, pts)

    def decode(self, meta, width=16, height=12, pts=0):
        self._frames.put(SimpleNamespace(image=np.zeros((height, width, 3), np.uint8), meta=meta, pts_ns=pts))


@pytest.fixture
def receivers(monkeypatch):
    opened = []

    def open_receiver(source, decoder, on_picture):
        opened.append(StandInReceiver(on_picture))
        return opened[-1]

    monkeypatch.setattr(link_camera, "_open", open_receiver)
    monkeypatch.setattr(link_camera, "_bytes_received", lambda receiver: receiver.bytes)
    return opened


@pytest_asyncio.fixture
async def camera(receivers):
    camera = LinkCamera(LENS)
    await camera.start()
    yield camera
    await camera.stop()


async def test_a_frame_carries_the_pose_it_was_stamped_with_and_the_lens_it_was_given(camera, receivers):
    receivers[0].send(stamp(7))
    frame = await camera.latest(timeout=2)
    assert frame.pose.position == Waypoint(36.5, -96.25, 61.0)
    assert (frame.pose.roll, frame.pose.pitch, frame.pose.yaw) == pytest.approx((0, 0, math.pi / 2))
    assert frame.pose.time == 1.5
    assert frame.intrinsics is LENS
    assert frame.sequence == 7


@pytest.mark.parametrize("roll,pitch,yaw", [(5, -10, 120), (-30, 20, -170), (0, 0, 0)])
def test_attitude_is_converted_to_roll_pitch_and_yaw(roll, pitch, yaw):
    (sr, cr), (sp, cp), (sy, cy) = ((math.sin(math.radians(a) / 2), math.cos(math.radians(a) / 2))
                                    for a in (roll, pitch, yaw))
    q = (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
         cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)
    pose = link_camera._pose(stamp(q_vehicle=q))
    assert [math.degrees(a) for a in (pose.roll, pose.pitch, pose.yaw)] == pytest.approx([roll, pitch, yaw])


async def test_only_the_newest_frame_is_kept_and_it_is_returned_once(camera, receivers):
    for sequence in (1, 2, 3):
        receivers[0].send(stamp(sequence))
    while receivers[0].waiting():
        await asyncio.sleep(0.001)
    await asyncio.sleep(0.01)
    assert (await camera.latest(timeout=2)).sequence == 3
    assert await camera.latest(timeout=0.01) is None


async def test_watching_the_next_frame_leaves_it_for_the_mission(camera, receivers):
    watching = asyncio.create_task(camera.next(timeout=2))
    await asyncio.sleep(0.01)
    receivers[0].send(stamp(5))
    assert (await watching).sequence == 5
    assert (await camera.latest(timeout=0)).sequence == 5


async def test_video_counts_as_received_even_when_no_frame_can_be_used(camera, receivers):
    assert camera.received() == Received(0, 0)
    receivers[0].bytes = 5000
    receivers[0].send(None)
    receivers[0].send(stamp(2))
    assert await camera.latest(timeout=2) is not None
    assert camera.received() == Received(1, 5000)


async def test_a_recording_gets_every_picture_as_sent_with_the_time_of_its_frame(camera, receivers):
    pictures = []
    assert camera.tap(pictures.append)
    for sequence, pts in ((1, 0), (2, 125_000_000), (3, 250_000_000)):
        receivers[0]._on_picture(b"video %d" % sequence, pts)
        await asyncio.sleep(0.01)
    assert [(picture.data, picture.encoding) for picture in pictures] == [
        (b"video 1", "h265"), (b"video 2", "h265"), (b"video 3", "h265")]
    receivers[0].decode(stamp(2), pts=125_000_400)
    assert (await camera.latest(timeout=2)).time == pictures[1].time
    receivers[0].decode(stamp(3), pts=250_000_000)
    assert (await camera.latest(timeout=2)).time == pictures[2].time


@pytest.mark.parametrize("unusable", [None, stamp(1, status=NO_POSITION), stamp(1, status=NO_ATTITUDE)])
async def test_frames_without_a_position_or_attitude_are_skipped(camera, receivers, caplog, unusable):
    for _ in range(3):
        receivers[0].send(unusable)
    assert await camera.latest(timeout=0.05) is None
    assert [record.levelname for record in caplog.records if record.name == link_camera.__name__] == ["WARNING"]
    receivers[0].send(stamp(2))
    assert (await camera.latest(timeout=2)).sequence == 2


async def test_frames_without_gimbal_data_or_with_the_nearest_sample_are_used(camera, receivers):
    receivers[0].send(stamp(status=NO_GIMBAL | GIMBAL_HELD | POSITION_HELD | ATTITUDE_HELD))
    assert await camera.latest(timeout=2) is not None


async def test_an_image_the_lens_was_not_calibrated_for_is_rejected(camera, receivers):
    receivers[0].send(stamp(1), width=8, height=6)
    with pytest.raises(ValueError):
        await camera.latest(timeout=2)
    receivers[0].send(stamp(2))
    assert (await camera.latest(timeout=2)).sequence == 2


async def test_stopping_ends_the_thread_and_it_can_start_again(receivers):
    camera = LinkCamera(LENS)
    await camera.stop()
    await camera.start()
    await camera.start()
    receivers[0].send(stamp(1))
    assert await camera.latest(timeout=2) is not None
    await camera.stop()
    assert receivers[0].stopped
    assert "link-camera" not in [thread.name for thread in threading.enumerate()]

    await camera.start()
    assert await camera.latest(timeout=0.01) is None
    receivers[1].send(stamp(2))
    assert (await camera.latest(timeout=2)).sequence == 2
    await camera.stop()
    assert len(receivers) == 2
