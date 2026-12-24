import asyncio
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import pytest_asyncio

from bv_autonomy.components.camera import bevy_camera as bevy
from bv_autonomy.types import Received


def packet(sequence=1, **changes):
    image = np.full((12, 16, 3), (10, 20, 30), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    jpeg = encoded.tobytes()
    header = dict(schema="bv.camera_frame", version=1, encoding="jpeg", camera_model="pinhole",
                  data_length=len(jpeg), width=16, height=12, sequence=sequence,
                  fx=120, fy=130, cx=7, cy=5, targets=[])
    header.update(changes)
    return json.dumps(header).encode() + b"\n", jpeg


@pytest_asyncio.fixture
async def stream_camera(drone, monkeypatch):
    connections = asyncio.Queue()

    async def connect(*args, **kwargs):
        return await connections.get()

    monkeypatch.setattr(bevy.asyncio, "open_connection", connect)
    monkeypatch.setattr(bevy, "_RECONNECT_DELAY_S", 0)
    camera = bevy.BevyCamera(drone)
    await camera.start()
    try:
        yield camera, connections
    finally:
        await camera.stop()


async def test_only_the_newest_frame_is_returned_with_the_pose_it_arrived_at(stream_camera, drone, monkeypatch):
    camera, connections = stream_camera
    reader, writer = asyncio.StreamReader(), Mock()
    connections.put_nowait((reader, writer))
    first_header, first_jpeg = packet(1)
    second_header, second_jpeg = packet(2, targets=[{"label": "person", "box": [1.0, 2.0, 3.5, 4.0]}])
    reader.feed_data(first_header[:7])
    assert await camera.latest(timeout=0.01) is None
    reader.feed_data(first_header[7:] + first_jpeg + second_header + second_jpeg[:20])
    await asyncio.sleep(0.01)
    captured_pose = drone.pose()
    monkeypatch.setattr(drone, "pose", lambda: captured_pose)
    reader.feed_data(second_jpeg[20:])
    await asyncio.sleep(0.01)
    monkeypatch.setattr(drone, "pose", lambda: pytest.fail("the pose is from when the frame arrived, not from decoding it"))
    result = await camera.latest(timeout=0)
    assert result.sequence == 2
    assert result.targets == [("person", (1.0, 2.0, 3.5, 4.0))]
    assert result.pose is captured_pose
    assert result.image.shape == (12, 16, 3)
    assert result.image[0, 0] == pytest.approx((10, 20, 30), abs=2)
    assert (result.intrinsics.fx, result.intrinsics.fy, result.intrinsics.cx, result.intrinsics.cy) == (120, 130, 7, 5)
    assert np.all(result.intrinsics.dist == 0)
    assert await camera.latest(timeout=0.001) is None
    assert camera.received() == Received(2, len(first_jpeg) + len(second_jpeg))
    await camera.stop()
    writer.close.assert_called_once()


async def test_watching_the_next_frame_leaves_it_for_the_mission(stream_camera):
    camera, connections = stream_camera
    reader = asyncio.StreamReader()
    connections.put_nowait((reader, Mock()))
    watching = asyncio.create_task(camera.next(timeout=2))
    await asyncio.sleep(0.01)
    header, jpeg = packet(3)
    reader.feed_data(header + jpeg)
    watched = await watching
    assert watched.sequence == 3 and watched.image.shape == (12, 16, 3)
    assert (await camera.latest(timeout=0)).sequence == 3
    assert await camera.next(timeout=0.001) is None


@pytest.mark.parametrize("cut", ["header", "image"])
async def test_a_dropped_stream_is_closed_and_the_camera_reconnects(stream_camera, cut):
    camera, connections = stream_camera
    dropped, good = asyncio.StreamReader(), asyncio.StreamReader()
    old_writer = Mock()
    connections.put_nowait((dropped, old_writer))
    connections.put_nowait((good, Mock()))
    header, jpeg = packet()
    dropped.feed_data(header[:10] if cut == "header" else header + jpeg[:10])
    dropped.feed_eof()
    good.feed_data(header + jpeg)
    assert (await camera.latest(timeout=2)).sequence == 1
    old_writer.close.assert_called_once()
