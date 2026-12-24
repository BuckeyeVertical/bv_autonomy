import asyncio
import json
import math
import socket
import time

import aiohttp
import cv2
import numpy as np
import pytest

from bv_autonomy.components.platform import FakePlatform
from bv_autonomy.components.recorder import McapRecorder
from bv_autonomy.components.recorder.bag import Bag
from bv_autonomy.geo import offset_m
from bv_autonomy.replay import __main__ as entry
from bv_autonomy.replay.bevy import bevy_states
from bv_autonomy.types import Intrinsics, Pose, Waypoint

LENS = Intrinsics(width=100, height=100, fx=100, fy=100, cx=50, cy=50, dist=np.zeros(5))
HOME = Waypoint(36.2, -96.0, 0.0)


@pytest.fixture
async def record(drone, tmp_path):
    """Records a second or less of whatever a test does."""
    async def make(during, sim_state=None):
        platform = FakePlatform(drone, [], LENS, fps=50)
        platform.sim_state = sim_state
        recorder = McapRecorder(tmp_path / "bags", platform, {})
        await platform.camera.start()
        await recorder.start()
        await during(recorder)
        await recorder.stop()
        await platform.camera.stop()
        return Bag(tmp_path / "bags" / "flight_1.mcap")

    return make


def free_port():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


def forward(state, entity):
    """Returns which way an entity's x axis points in the world."""
    x, y, z, w = state["entities"][entity]["orientation_xyzw"]
    return 1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)


def left(state, entity):
    """Returns which way an entity's y axis points in the world."""
    x, y, z, w = state["entities"][entity]["orientation_xyzw"]
    return 2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)


@pytest.mark.parametrize("roll, pitch, yaw, nose, left_wing", [
    (0, 0, 0, (0, 1, 0), (-1, 0, 0)),
    (0, 0, 90, (1, 0, 0), (0, 1, 0)),
    (0, 90, 0, (0, 0, 1), (-1, 0, 0)),
    (90, 0, 0, (0, 1, 0), (0, 0, 1)),
])
async def test_bevy_sees_a_real_flight_the_way_the_drone_flew(record, drone, monkeypatch, roll, pitch, yaw, nose,
                                                              left_wing):
    pose = Pose(Waypoint(36.2009, -96.001, 50.0), *(math.radians(angle) for angle in (roll, pitch, yaw)), 0.0)
    monkeypatch.setattr(drone, "pose", lambda: pose)
    bag = await record(lambda recorder: asyncio.sleep(0.3))
    states = [json.loads(state.data) for state in bevy_states(bag, HOME, 0.0)]
    assert len(states) >= 5
    vehicle, camera = states[0]["entities"]
    assert (vehicle["id"], camera["id"]) == ("vehicle/x500", "camera/drone")
    assert vehicle["position_m"] == pytest.approx([*offset_m(HOME, pose.position), 50.0])
    assert forward(states[0], 0) == pytest.approx(nose, abs=1e-6)
    assert left(states[0], 0) == pytest.approx(left_wing, abs=1e-6)
    assert forward(states[0], 1) == pytest.approx((0, 0, -1), abs=1e-6)


async def test_bevy_is_sent_smooth_motion_between_poses(record, drone, monkeypatch):
    began = time.monotonic()

    def pose():
        t = time.monotonic() - began
        return Pose(Waypoint(36.2 + t * 1e-4, -96.0, 50.0), 0, 0, math.radians(179) + t, t)

    monkeypatch.setattr(drone, "pose", pose)
    bag = await record(lambda recorder: asyncio.sleep(0.6))
    states = list(bevy_states(bag, HOME, 0.0))
    values = [json.loads(state.data) for state in states]
    assert np.diff([state.time for state in states]) == pytest.approx(1 / 30, abs=1e-3)
    assert np.diff([value["sim_time_ns"] for value in values]) == pytest.approx(1e9 / 30, abs=1e6)
    north = [value["entities"][0]["position_m"][1] for value in values]
    assert np.diff(north) == pytest.approx(offset_m(HOME, Waypoint(36.2001, -96.0, 0))[1] / 30, rel=0.1)
    headings = [math.atan2(*forward(value, 0)[:2]) for value in values]
    assert np.abs(np.diff(np.unwrap(headings))).max() < 0.05


async def test_a_flight_in_the_simulator_is_replayed_from_its_own_state(record):
    lines = [b'{"sequence": %d}\n' % number for number in range(10)]

    async def send(_reader, writer):
        writer.writelines(lines)
        await writer.drain()

    server = await asyncio.start_server(send, "127.0.0.1", 0)
    bag = await record(lambda recorder: asyncio.sleep(0.2), server.sockets[0].getsockname())
    server.close()
    assert [state.data for state in bevy_states(bag, HOME, 0.0)] == lines


async def test_the_page_and_bevy_are_played_the_flight_together(record, monkeypatch, capsys):
    red = np.zeros((40, 60, 3), np.uint8)
    red[:] = (0, 0, 255)
    crop = cv2.imencode(".jpg", red)[1].tobytes()

    async def fly(recorder):
        await asyncio.sleep(0.05)
        recorder.record_jpeg("dashboard/pictures", "/crop/a.jpg?-1", crop)
        for number in range(8):
            recorder.record("dashboard", {"number": number, "targets": [{"picture": "/crop/a.jpg?-1"}]})
            await asyncio.sleep(0.1)

    bag = await record(fly)
    monkeypatch.setattr(entry, "DASHBOARD_PORT", free_port())
    monkeypatch.setattr(entry, "BEVY_PORT", free_port())
    url = f"http://127.0.0.1:{entry.DASHBOARD_PORT}"
    pressed = asyncio.Event()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr("builtins.input",
                        lambda prompt: asyncio.run_coroutine_threadsafe(pressed.wait(), loop).result())
    playing = asyncio.create_task(entry.replay(bag, 0.0))
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                page = await session.ws_connect(f"{url}/ws")
                break
            except aiohttp.ClientError:
                await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("127.0.0.1", entry.BEVY_PORT)
        assert (await page.receive_json())["number"] == 0
        async with session.get(f"{url}/crop/a.jpg?-1&attempt=0") as response:
            assert await response.read() == crop
        await page.send_json({"type": "press", "button": "return_home"})
        await page.send_json({"type": "answer", "target": "a", "approved": True})
        pressed.set()
        async with session.get(f"{url}/camera.jpg") as response:
            picture = cv2.imdecode(np.frombuffer(await response.read(), np.uint8), cv2.IMREAD_COLOR)
        assert picture.shape == (100, 100, 3)
        first = json.loads(await reader.readline())
        numbers = [first["sequence"]]
        shown = []
        async for message in page:
            shown.append(message.json()["number"])
        numbers += [json.loads(line)["sequence"] for line in (await reader.read()).splitlines()]
        writer.close()
    await playing
    assert shown == sorted(shown) and shown[-1] == 7
    assert numbers == list(range(len(numbers))) and len(numbers) >= 20
    assert "satellite_map --lat" in capsys.readouterr().out
