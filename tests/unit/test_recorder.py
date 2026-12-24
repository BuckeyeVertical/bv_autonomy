import asyncio
import base64
import logging
import socket
import threading
import time

import cv2
import numpy as np
import pytest

from bv_autonomy import paths
from bv_autonomy.components.camera.bevy_camera import BEVY_INTRINSICS
from bv_autonomy.components.detector import FakeDetector
from bv_autonomy.components.gcs import BvGcs, NullGcs
from bv_autonomy.components.payload import FakePayload
from bv_autonomy.components.platform import FakePlatform
from bv_autonomy.components.platform.fake_world import Target
from bv_autonomy.components.recorder import FakeRecorder, McapRecorder, RecordedGcs, RecordedPayload, mcap_recorder
from bv_autonomy.components.recorder.bag import Bag
from bv_autonomy.components.stitcher import FakeStitcher
from bv_autonomy.missions.base import start_logging
from bv_autonomy.missions.suas2027 import MissionState, Site, Suas2027
from bv_autonomy.types import Answer, ApprovalRequest, Detection, Intrinsics, Picture, Waypoint

LENS = Intrinsics(width=100, height=100, fx=100, fy=100, cx=50, cy=50, dist=np.zeros(5))
RECORDER_LOG = mcap_recorder.__name__


def bags(directory=None):
    return sorted((directory or paths.SUAS2027_OUTPUT / "bags").glob("*.mcap"))


def values(bag, topic):
    return [message.value() for message in bag.messages([topic])]


def spread(items, topic):
    return [message.time for message in items if message.topic == topic]


async def until(ready, timeout=5):
    async def wait():
        while not (found := ready()):
            await asyncio.sleep(0.005)
        return found

    return await asyncio.wait_for(wait(), timeout)


@pytest.fixture
def platform(drone, targets):
    return FakePlatform(drone, targets, LENS, fps=50)


@pytest.fixture
def recorder(platform, tmp_path):
    return McapRecorder(tmp_path / "bags", platform, {"mission": "test"})


@pytest.fixture
def state(site, drone):
    """A mission with one lap and the scan left, flown slowly enough for the fake camera to see a target."""
    drone._speedup = 20
    drone._climb_rate = drone._default_speed = 100
    state = MissionState.new(Site(laps={"a": site.laps}, scan_area=site.scan_area), "a", BEVY_INTRINSICS)
    state.laps_left = 1
    return state


@pytest.fixture
def make_mission(platform, targets, tmp_path):
    """Builds 2027 missions that really record, with the dashboard's real server on a free port."""
    def make(state, use_gcs=True, record=True):
        mission = Suas2027(state, platform, FakeDetector(targets), use_gcs, record)
        mission.stitcher = FakeStitcher(tmp_path / "map", keep_every=1)
        if use_gcs:
            with socket.socket() as free:
                free.bind(("127.0.0.1", 0))
                port = free.getsockname()[1]
            mission.gcs = RecordedGcs(BvGcs(platform.drone, platform.camera, host="127.0.0.1", port=port),
                                      mission.recorder)
        return mission

    return make


def on_the_first_row(state):
    a, b = state.scan_route[:2]
    return Target("person", Waypoint((a.lat + b.lat) / 2, (a.lon + b.lon) / 2, 0.0))


async def fly(mission, resuming=False):
    start_logging(paths.SUAS2027_OUTPUT / "logs")
    mission.state.save()
    try:
        await mission.connect(resuming)
        await asyncio.wait_for(mission.start(), 20)
    finally:
        await mission.disconnect()


async def test_everything_a_mission_sees_and_does_is_in_its_bag(make_mission, state, targets):
    targets.append(on_the_first_row(state))
    mission = make_mission(state)

    async def deliver():
        waiting = await until(lambda: mission.gcs.screen().state["targets"], 15)
        await asyncio.sleep(0.3)
        mission.gcs._gcs._on_message({"type": "answer", "target": waiting[0]["id"], "approved": True})

    await asyncio.gather(fly(mission), deliver())
    [path] = bags()
    bag = Bag(path)
    assert bag.finished
    assert {"mission": "suas2027", "detector": "FakeDetector", "platform": "FakePlatform",
            "camera": "FakeCamera"}.items() <= bag.about().items()
    assert {message.topic for message in bag.messages()} == {
        "telemetry", "location", "camera", "camera/frame", "detections", "camera/boxes", "report/mission_state",
        "report/path_progress", "report/laps", "report/took_off", "report/delivered", "report/confirm_window",
        "report/drop_point", "report/map", "operator/answer", "payload/release", "dashboard", "dashboard/pictures",
        "log"}

    assert values(bag, "payload/release") == ["bottle"]
    assert values(bag, "report/mission_state")[-1] == "landed"
    shown = [screen for screen in values(bag, "dashboard") if screen["targets"]]
    [answer] = values(bag, "operator/answer")
    assert answer["approved"] is True and answer["target"]["id"] == shown[0]["targets"][0]["id"]
    pictures = {picture["frame_id"] for picture in values(bag, "dashboard/pictures")}
    assert {target["picture"] for screen in shown for target in screen["targets"]} <= pictures


async def test_every_box_is_drawn_on_the_frame_it_was_found_in(drone, tmp_path):
    targets = [Target("person", Waypoint(drone.home().lat, drone.home().lon, 0.0))]
    platform = FakePlatform(drone, targets, LENS, fps=50)
    recorder = McapRecorder(tmp_path / "bags", platform, {})
    drone._position = Waypoint(drone.home().lat, drone.home().lon, 20.0)
    detector = FakeDetector(targets)
    await detector.start()
    await platform.camera.start()
    await recorder.start()
    for _ in range(5):
        frame = await platform.camera.latest(timeout=2)
        recorder.record_detections(frame, await detector.detect(frame))
    await recorder.stop()
    await platform.camera.stop()
    messages = list(Bag(bags(recorder._directory)[0]).messages())
    pictures = {message.time: message.value() for message in messages if message.topic == "camera"}
    boxes = {message.time: message.value() for message in messages if message.topic == "camera/boxes"}
    found = {message.time: message.value()["found"] for message in messages if message.topic == "detections"}
    assert len(boxes) == 5 and boxes.keys() == found.keys() and boxes.keys() <= pictures.keys()
    for at, drawing in boxes.items():
        image = cv2.imdecode(np.frombuffer(base64.b64decode(pictures[at]["data"]), np.uint8), cv2.IMREAD_COLOR)
        corners = drawing["points"][0]["points"]
        x1, y1, x2, y2 = found[at][0]["box"]
        assert (corners[0], corners[2]) == ({"x": x1, "y": y1}, {"x": x2, "y": y2})
        blue, green, red = image[int((y1 + y2) / 2), int((x1 + x2) / 2)]
        assert red > 150 and green < 100


async def test_a_flight_without_the_gcs_is_recorded_too(make_mission, state):
    await fly(make_mission(state, use_gcs=False))
    topics = {message.topic for message in Bag(bags()[0]).messages()}
    assert {"telemetry", "camera", "detections", "report/mission_state", "log"} <= topics
    assert not {"dashboard", "operator/answer"} & topics


@pytest.mark.filterwarnings("error")
async def test_a_mission_that_isnt_recorded_flies_the_same_and_leaves_no_file(make_mission, state, drone):
    await fly(make_mission(state, record=False))
    assert MissionState.load().returning and not drone.in_air()
    assert not (paths.SUAS2027_OUTPUT / "bags").exists()


async def test_a_resumed_mission_starts_another_file(make_mission, state, drone, monkeypatch):
    async def fail(*args, **kwargs):
        raise RuntimeError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(drone, "fly_mission", fail)
        with pytest.raises(RuntimeError):
            await fly(make_mission(state))
    first = bags()[0].read_bytes()
    await fly(make_mission(MissionState.load()), resuming=True)
    assert [path.name for path in bags()] == ["flight_1.mcap", "flight_2.mcap"]
    assert bags()[0].read_bytes() == first
    assert values(Bag(bags()[1]), "report/mission_state")[-1] == "landed"


async def test_the_mission_flies_on_when_its_recording_fails(make_mission, state, drone, caplog):
    paths.SUAS2027_OUTPUT.mkdir(parents=True)
    (paths.SUAS2027_OUTPUT / "bags").write_text("not a folder")
    await fly(make_mission(state))
    assert MissionState.load().returning and not drone.in_air()
    assert [record.levelname for record in caplog.records if record.name == RECORDER_LOG].count("ERROR") == 1


async def test_a_disk_that_fails_partway_ends_the_recording_once(recorder, platform, monkeypatch, caplog):
    await platform.camera.start()
    await recorder.start()
    await asyncio.sleep(0.05)

    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(mcap_recorder.Writer, "add_message", fail)
    await until(lambda: not recorder._recording)
    for _ in range(100):
        recorder.record("report/x", 1)
    assert recorder._queue.empty()
    await recorder.stop()
    await platform.camera.stop()
    assert [record.levelname for record in caplog.records if record.name == RECORDER_LOG] == ["ERROR"]


async def test_a_slow_disk_only_costs_pictures_and_never_waits(recorder, platform, monkeypatch, caplog):
    monkeypatch.setattr(mcap_recorder, "_MAX_WAITING_BYTES", 5 * 100 * 100 * 3)
    writing = threading.Event()
    add_message = mcap_recorder.Writer.add_message

    def stuck(*args, **kwargs):
        writing.wait()
        return add_message(*args, **kwargs)

    monkeypatch.setattr(mcap_recorder.Writer, "add_message", stuck)
    await platform.camera.start()
    await recorder.start()
    slowest = 0.0
    for number in range(30):
        frame = await platform.camera.latest(timeout=2)
        started = time.monotonic()
        recorder.record("report/number", number)
        recorder.record_detections(frame, [Detection("person", 0.9, (1, 2, 3, 4), frame)])
        slowest = max(slowest, time.monotonic() - started)
    writing.set()
    await recorder.stop()
    await platform.camera.stop()
    assert slowest < 0.05
    bag = Bag(bags(recorder._directory)[0])
    assert values(bag, "report/number") == list(range(30))
    assert len(values(bag, "detections")) == 30
    kept, left_out = len(values(bag, "camera")), recorder._left_out
    assert 5 <= kept < 15 and left_out >= 15
    assert [r.levelname for r in caplog.records if r.name == RECORDER_LOG] == ["WARNING", "WARNING"]


async def test_pictures_stop_before_the_disk_is_full(recorder, platform, monkeypatch):
    monkeypatch.setattr(mcap_recorder, "_MIN_FREE_BYTES", float("inf"))
    monkeypatch.setattr(mcap_recorder, "_SYNC_PERIOD_S", 0.0)
    await platform.camera.start()
    await recorder.start()
    await until(lambda: recorder._left_out)
    recorder.record("report/after", True)
    await recorder.stop()
    await platform.camera.stop()
    assert values(Bag(bags(recorder._directory)[0]), "report/after") == [True]


async def test_a_flight_that_is_cut_off_can_be_read_up_to_its_end(recorder, platform, tmp_path):
    await platform.camera.start()
    await recorder.start()
    for number in range(400):
        recorder.record("report/number", number)
        await asyncio.sleep(0.001)
    await recorder.stop()
    await platform.camera.stop()
    whole = bags(recorder._directory)[0].read_bytes()
    cut = tmp_path / "cut.mcap"
    for part in (0.3, 0.6, 0.9):
        cut.write_bytes(whole[:int(len(whole) * part)])
        bag = Bag(cut)
        numbers = values(bag, "report/number")
        assert not bag.finished and bag.about()["mission"] == "test"
        assert numbers == list(range(len(numbers))) and len(numbers) > 400 * part - 200


async def test_video_is_kept_exactly_as_it_was_sent(recorder, platform, monkeypatch):
    receivers = []
    monkeypatch.setattr(platform.camera, "tap", lambda receive: receivers.append(receive) or True)
    await platform.camera.start()
    await recorder.start()
    sent = [Picture(b"\x00\x00\x00\x01 picture %d" % n, "h265", time.monotonic() + n / 8) for n in range(5)]
    for picture in sent:
        await asyncio.to_thread(receivers[0], picture)
    recorder.record_detections(await platform.camera.latest(timeout=2), [])
    await recorder.stop()
    await platform.camera.stop()
    messages = list(Bag(bags(recorder._directory)[0]).messages(["camera"]))
    assert [base64.b64decode(message.value()["data"]) for message in messages] == [picture.data for picture in sent]
    assert {message.value()["format"] for message in messages} == {"h265"}
    assert np.diff([message.time for message in messages]) == pytest.approx(1 / 8, abs=1e-3)


async def test_the_simulators_state_is_kept_exactly_as_it_was_sent(platform, tmp_path):
    lines = [b'{"sequence": %d, "x": 1.50}\n' % n for n in range(20)]

    async def send(_reader, writer):
        writer.writelines(lines)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(send, "127.0.0.1", 0)
    platform.sim_state = server.sockets[0].getsockname()
    recorder = McapRecorder(tmp_path / "bags", platform, {})
    await platform.camera.start()
    await recorder.start()
    await asyncio.sleep(0.2)
    await recorder.stop()
    await platform.camera.stop()
    server.close()
    assert [message.data for message in Bag(bags(tmp_path / "bags")[0]).messages(["sim_state"])] == lines


async def test_what_fails_to_record_is_logged_and_the_rest_carries_on(recorder, platform, monkeypatch, caplog):
    monkeypatch.setattr(platform.drone, "battery", lambda: 1 / 0)
    await platform.camera.start()
    await recorder.start()
    await asyncio.sleep(0.05)
    recorder.record("report/odd", {"not JSON": np.float32(1.5)})
    await recorder.stop()
    await platform.camera.stop()
    bag = Bag(bags(recorder._directory)[0])
    assert values(bag, "camera") and values(bag, "report/odd") == [{"not JSON": "1.5"}]
    assert not values(bag, "telemetry")
    assert "ERROR" in [record.levelname for record in caplog.records if record.name == RECORDER_LOG]


async def test_the_log_is_kept_with_its_levels_and_only_while_recording(recorder, platform):
    source = logging.getLogger("bv_autonomy.somewhere")
    source.setLevel(logging.DEBUG)
    await platform.camera.start()
    await recorder.start()
    source.debug("one")
    source.warning("two %d", 2)
    await recorder.stop()
    source.warning("three")
    await platform.camera.stop()
    kept = [line for line in values(Bag(bags(recorder._directory)[0]), "log") if line["name"] == source.name]
    assert [(line["level"], line["message"]) for line in kept] == [(1, "one"), (3, "two 2")]


async def test_stopping_a_recorder_that_never_started_does_nothing(recorder):
    recorder.record("report/x", 1)
    await recorder.stop()
    assert not recorder._directory.exists()


async def test_an_answer_is_recorded_with_the_target_as_it_was_then():
    recorder, hiker = FakeRecorder(), ApprovalRequest("person", Waypoint(1, 2, 3), 0.9, b"jpeg")

    class Answers(NullGcs):
        async def ask(self, requests, timeout, rejected=()):
            return Answer(requests[0], False) if requests else None

    gcs = RecordedGcs(Answers(), recorder)
    assert await gcs.ask([hiker], timeout=0) == Answer(hiker, False)
    hiker.position = Waypoint(7, 8, 9)
    assert await gcs.ask([], timeout=1) is None
    (topic, answer), nothing = recorder.recorded
    assert topic == "operator/answer" and nothing == ("operator/answer", None)
    assert answer["target"]["position"]["lat"] == 1 and answer["approved"] is False


async def test_a_release_is_recorded_when_it_starts():
    recorder, payload = FakeRecorder(), FakePayload()
    dropping = asyncio.create_task(RecordedPayload(payload, recorder).release("bottle"))
    await asyncio.sleep(0)
    assert recorder.recorded == [("payload/release", "bottle")]
    await dropping
    assert [action for _, action, _ in payload.log] == ["release"]
