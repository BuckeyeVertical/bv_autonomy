import asyncio
import runpy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest

from bv_autonomy import paths
from bv_autonomy.components.camera.bevy_camera import BEVY_INTRINSICS
from bv_autonomy.components.detector import (
    BevyDetector, DfineDetector, FakeDetector, LtdetrDetector, TensorrtDetector,
)
from bv_autonomy.components.drone import PilotTookOver
from bv_autonomy.components.gcs import BvGcs, NullGcs
from bv_autonomy.components.platform import FakePlatform
from bv_autonomy.components.platform.fake_world import Target
from bv_autonomy.components.recorder import FakeRecorder
from bv_autonomy.components.stitcher import FakeStitcher
from bv_autonomy.geo import distance_m
from bv_autonomy.missions.base import fly_until
from bv_autonomy.missions.confirmation import Sighting
from bv_autonomy.missions.suas2027 import MissionState, Site, Suas2027, sites
from bv_autonomy.missions.suas2027.suas2027 import (
    DELIVER_ALT, DELIVER_TOLERANCE, LAP_COUNT, LAP_SPEED, LAP_TOLERANCE, PAYLOAD_SLOT, SCAN_SPEED, SCAN_TOLERANCE,
    TRANSIT_SPEED,
)
from bv_autonomy.types import (
    Answer, Detection, Frame, Intrinsics, Pose, VideoSettings, Waypoint, WaypointSequence,
)

MAX_WAYPOINT_MISS_M = 30.48


@pytest.fixture
def lap(site):
    return site.laps


@pytest.fixture
def site_2027(site):
    return Site(laps={"a": site.laps}, scan_area=site.scan_area)


@pytest.fixture
def make_mission(drone, gcs, targets, tmp_path):
    """Builds 2027 missions on a fake platform, with fakes for the detector, stitcher and GCS."""
    small = Intrinsics(width=100, height=100, fx=100, fy=100, cx=50, cy=50, dist=np.zeros(5))

    def make(state, use_gcs=True):
        mission = Suas2027(state, FakePlatform(drone, targets, small, fps=50), FakeDetector(targets), use_gcs)
        mission.stitcher = FakeStitcher(tmp_path / "map", keep_every=1)
        mission.gcs = gcs
        mission.recorder = FakeRecorder()
        return mission

    return make


def laps_only(lap, laps_left):
    """Returns a state with no scan, for tests of laps alone."""
    return MissionState(lap=lap, laps_left=laps_left, scan_route=WaypointSequence())


async def test_flies_every_lap_back_to_its_start_then_lands(make_mission, drone, lap):
    await asyncio.wait_for(make_mission(laps_only(lap, LAP_COUNT)).start(), 5)
    assert drone.takeoffs == [lap[0].alt]
    assert drone.reached == lap * LAP_COUNT + [lap[0]]
    assert drone.flights == [(LAP_SPEED, LAP_TOLERANCE)]
    assert MissionState.load() == MissionState(lap=lap, laps_left=0, scan_route=WaypointSequence(),
                                                returning=True)
    assert not drone.in_air()


@pytest.mark.parametrize("extra_points,laps_left", [(0, 3), (1, 2)])
async def test_a_lap_counts_once_the_drone_is_back_at_its_start(make_mission, drone, lap, monkeypatch,
                                                                extra_points, laps_left):
    async def fly_part(route, speed, tolerance, on_progress):
        for reached in range(len(lap) + extra_points + 1):
            on_progress(reached)
        raise RuntimeError("pilot took over")

    monkeypatch.setattr(drone, "fly_mission", fly_part)
    state = laps_only(lap, 3)
    state.save()
    with pytest.raises(RuntimeError):
        await make_mission(state).start()
    assert MissionState.load().laps_left == laps_left


async def test_resuming_restarts_the_lap_it_was_on(make_mission, drone, gcs, lap):
    task = asyncio.create_task(make_mission(laps_only(lap, 3)).start())
    await gcs.wait_reached(len(lap) + 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    saved = MissionState.load()
    laps_left = saved.laps_left
    assert 0 < laps_left < 3
    assert drone.holds == 1
    drone.reached.clear()
    mission = make_mission(saved)
    mission.preflight_checks(resuming=True)
    await asyncio.wait_for(mission.start(), 5)
    assert drone.reached == lap * laps_left + [lap[0]]
    assert len(drone.takeoffs) == 1


async def test_ending_laps_skips_the_rest_and_returns_home(make_mission, drone, gcs, lap):
    task = asyncio.create_task(make_mission(laps_only(lap, 5)).start())
    await gcs.wait_reached(2)
    gcs.signal("end_laps").set()
    await asyncio.wait_for(task, 5)
    assert len(drone.reached) < len(lap) * 5
    assert drone.holds == 1
    assert MissionState.load().laps_left == 0
    assert not drone.in_air()


async def test_return_home_stops_laps_and_a_resume_stays_down(make_mission, drone, gcs, lap):
    task = asyncio.create_task(make_mission(laps_only(lap, 5)).start())
    await gcs.wait_reached(2)
    gcs.signal("return_home").set()
    await asyncio.wait_for(task, 5)
    saved = MissionState.load()
    assert saved.returning and saved.laps_left > 0
    assert not drone.in_air()
    await asyncio.wait_for(make_mission(saved).start(), 5)
    assert len(drone.takeoffs) == 1


def test_waypoints_are_reached_within_the_100_ft_the_rules_ask_for():
    assert LAP_TOLERANCE < MAX_WAYPOINT_MISS_M


@pytest.mark.parametrize("resume,gcs_on", [(False, True), (True, False)])
async def test_main_flies_the_picked_lap_or_the_saved_one(drone, lap, site_2027, monkeypatch, resume, gcs_on):
    from bv_autonomy.missions.suas2027 import __main__ as entry

    site_2027.laps["b"] = WaypointSequence(reversed(lap))
    saved = laps_only(lap, 1)
    saved.save()
    old_log = paths.SUAS2027_OUTPUT / "logs" / "last_run.log"
    old_log.parent.mkdir(parents=True)
    old_log.write_text("")
    calls = []
    detector = FakeDetector([])

    class StandInMission:
        def __init__(self, state, platform, picked, use_gcs, record):
            assert picked is detector and use_gcs is gcs_on
            assert state == MissionState.load() == (
                saved if resume else MissionState.new(site_2027, "b", platform.intrinsics))

        async def connect(self, resuming):
            assert resuming is resume
            calls.append("connected")

        async def start(self):
            calls.append("started")

        async def disconnect(self):
            calls.append("disconnected")

    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    monkeypatch.setattr(entry, "SITE", site_2027)
    monkeypatch.setattr(entry, "Suas2027", StandInMission)
    await entry.main(FakePlatform(drone), detector, lap=None if resume else "b", resume=resume, use_gcs=gcs_on,
                     record=False)
    assert calls == ["connected", "started", "disconnected"]
    assert old_log.exists() is resume


@pytest.mark.parametrize("options, asked", [([], False), (["--record"], True)])
def test_a_recording_is_asked_for_by_name(monkeypatch, options, asked):
    launched = []

    def run(main):
        launched.append(main.cr_frame.f_locals["record"])
        main.close()

    monkeypatch.setattr(asyncio, "run", run)
    monkeypatch.setattr("sys.argv", ["suas2027", "--lap", "a", *options])
    runpy.run_path(str(Path(sites.__file__).with_name("__main__.py")), run_name="__main__")
    assert launched == [asked]


def test_every_detector_can_be_picked_by_name():
    from bv_autonomy.missions.suas2027.detectors import DETECTORS

    assert {name: type(build()) for name, build in DETECTORS.items()} == {
        "fake": BevyDetector, "ltdetr": LtdetrDetector, "dfine": DfineDetector, "tensorrt": TensorrtDetector}


@pytest.mark.parametrize("options, picked", [
    ([], BevyDetector),
    (["--detector", "dfine"], DfineDetector),
    (["--platform", "x650"], LtdetrDetector),
    (["--platform", "comp_drone", "--detector", "tensorrt"], TensorrtDetector),
    (["--platform", "x650", "--detector", "fake"], None),
])
def test_the_detector_follows_the_platform_unless_one_is_named(monkeypatch, options, picked):
    launched = []

    def run(main):
        launched.append(type(main.cr_frame.f_locals["detector"]))
        main.close()

    monkeypatch.setattr(asyncio, "run", run)
    monkeypatch.setattr("sys.argv", ["suas2027", "--lap", "a", *options])
    launch = Path(sites.__file__).with_name("__main__.py")
    if picked is None:
        with pytest.raises(SystemExit):
            runpy.run_path(str(launch), run_name="__main__")
    else:
        runpy.run_path(str(launch), run_name="__main__")
        assert launched == [picked]


async def test_a_pilot_takeover_stops_the_mission_and_keeps_the_lap(make_mission, drone, gcs, lap):
    task = asyncio.create_task(make_mission(laps_only(lap, 3)).start())
    await gcs.wait_reached(len(lap) + 2)
    drone.take_over()
    with pytest.raises(PilotTookOver):
        await asyncio.wait_for(task, 5)
    assert drone.holds == 0
    assert drone.in_air()
    saved = MissionState.load()
    assert 0 < saved.laps_left < 3
    assert not saved.returning


async def test_a_pilot_landing_manually_ends_the_return_without_a_hold(make_mission, drone, gcs, lap, monkeypatch):
    go_home = drone.return_home

    async def taken_over_on_the_way():
        asyncio.get_running_loop().call_later(0.001, drone.take_over)
        drone._speedup = 1
        await go_home()

    monkeypatch.setattr(drone, "return_home", taken_over_on_the_way)
    with pytest.raises(PilotTookOver):
        await asyncio.wait_for(make_mission(laps_only(lap, 1)).start(), 5)
    assert drone.holds == 0
    assert MissionState.load().returning


class Operator:
    """Stands in for the GCS's ask. A test sees each target the mission asks about, and answers when it likes."""

    def __init__(self, gcs, monkeypatch):
        self._targets = []
        self._seen = []
        self._answer = None
        self.rejected = []
        monkeypatch.setattr(gcs, "ask", self._ask)

    async def _ask(self, requests, timeout, rejected):
        assert timeout == 0
        self._targets, self.rejected = requests, rejected
        self._answer = asyncio.get_running_loop().create_future()
        return await self._answer

    def _unseen(self):
        return [target for target in self._targets if not any(target is seen for seen in self._seen)]

    async def next_target(self):
        """Waits for a target it hasn't returned yet."""
        await until(self._unseen)
        self._seen.append(self._unseen()[0])
        return self._seen[-1]

    async def answer(self, target, approved):
        """Answers about a target once the mission is asking, and waits for the mission to hear it."""
        await until(lambda: self._answer is not None and not self._answer.done())
        self._answer.set_result(Answer(target, approved))
        await asyncio.sleep(0.01)


@pytest.fixture
def operator(gcs, monkeypatch):
    return Operator(gcs, monkeypatch)


@pytest.fixture
def scan(site_2027, drone):
    """A state with only the scan left, flown slowly enough for the fake camera to see every target."""
    drone._speedup = 20
    drone._climb_rate = drone._default_speed = 100
    state = MissionState.new(site_2027, "a", BEVY_INTRINSICS)
    state.laps_left = 0
    return state


def along(route, row, fraction):
    """Returns the point this far along a scan row, on the ground."""
    a, b = route[2 * row], route[2 * row + 1]
    return Waypoint(a.lat + (b.lat - a.lat) * fraction, a.lon + (b.lon - a.lon) * fraction, 0.0)


async def start(mission):
    """Starts the mission's camera and detector, then the mission."""
    await mission.camera.start()
    await mission.detector.start()
    return asyncio.create_task(mission.start())


async def until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 5)


async def test_the_scan_never_stops_for_an_unanswered_target_then_holds_at_the_end(make_mission, drone, targets,
                                                                                   operator, scan):
    route = list(scan.scan_route)
    targets.append(Target("person", along(route, 0, 0.5)))
    task = await start(make_mission(scan))
    request = await operator.next_target()
    assert distance_m(request.position, targets[0].position) < 2
    assert request.crop.startswith(b"\xff\xd8")
    await until(lambda: drone.holds == 1)
    assert drone.reached == route
    assert drone.flights == [(SCAN_SPEED, SCAN_TOLERANCE)]
    assert drone.gotos == [(route[0], TRANSIT_SPEED, SCAN_TOLERANCE)]
    assert not task.done()
    assert MissionState.load().unanswered == [request]
    await operator.answer(request, True)
    await asyncio.wait_for(task, 5)
    assert MissionState.load().delivered == Sighting("person", request.position)


@pytest.mark.parametrize("rejected_during", ["the scan", "the hold after it"])
async def test_rejecting_every_target_leaves_the_drone_holding_until_the_operator_takes_one_back(
        make_mission, drone, gcs, targets, operator, scan, rejected_during):
    targets.append(Target("person", along(scan.scan_route, 0, 0.3)))
    task = await start(make_mission(scan))
    request = await operator.next_target()
    if rejected_during == "the hold after it":
        await until(lambda: drone.holds == 1)
    await operator.answer(request, False)
    await until(lambda: drone.holds == 1)
    await asyncio.sleep(0.2)
    assert not task.done()
    saved = MissionState.load()
    assert saved.unanswered == [] and saved.rejected == operator.rejected == [request]

    await operator.answer(request, None)
    saved = MissionState.load()
    assert saved.unanswered == [request] and saved.rejected == []
    await operator.answer(request, True)
    await asyncio.wait_for(task, 5)
    assert MissionState.load().delivered == Sighting("person", request.position)
    assert gcs.reported("mission_state") == ["takeoff", "scan", "wait", "deliver", "return", "landed"]


async def test_the_operator_can_send_the_drone_home_after_rejecting_every_target(make_mission, drone, gcs, targets,
                                                                                 operator, scan):
    targets.append(Target("person", along(scan.scan_route, 0, 0.5)))
    task = await start(make_mission(scan))
    request = await operator.next_target()
    await operator.answer(request, False)
    await until(lambda: drone.holds == 1)
    gcs.signal("return_home").set()
    await asyncio.wait_for(task, 5)
    saved = MissionState.load()
    assert saved.rejected == [request] and saved.delivered is None
    assert not drone.in_air()


async def test_targets_queue_up_and_can_be_answered_in_any_order(make_mission, targets, operator, scan):
    route = list(scan.scan_route)
    targets += [Target("person", along(route, 0, 0.3)), Target("person", along(route, 1, 0.3))]
    mission = make_mission(scan)
    task = await start(mission)
    first, second = await operator.next_target(), await operator.next_target()
    assert distance_m(first.position, targets[0].position) < 2
    assert distance_m(second.position, targets[1].position) < 2
    await operator.answer(second, False)
    await operator.answer(first, True)
    await asyncio.wait_for(task, 5)
    saved = MissionState.load()
    assert saved.rejected == [second]
    assert saved.delivered == Sighting("person", first.position)
    assert [action[1:] for action in mission.platform.payload.log] == [("release", PAYLOAD_SLOT)]


async def test_deploying_leaves_the_scan_to_deliver_then_finishes_it_without_asking_again(make_mission, drone, targets,
                                                                                          operator, scan):
    route = list(scan.scan_route)
    targets += [Target("person", along(route, 0, 0.3)), Target("person", along(route, 1, 0.3))]
    mission = make_mission(scan)
    task = await start(mission)
    request = await operator.next_target()
    left_from = drone.position()
    await operator.answer(request, True)
    await asyncio.wait_for(task, 5)

    to_start, drop, back = drone.gotos
    assert (drop[0].lat, drop[0].lon, drop[0].alt) == (request.position.lat, request.position.lon, DELIVER_ALT)
    assert drop[1:] == (TRANSIT_SPEED, DELIVER_TOLERANCE)
    assert distance_m(back[0], left_from) < 20
    assert drone.reached == [route[0], back[0], *route[1:]]
    saved = MissionState.load()
    assert saved.target is None and saved.unanswered == [] and saved.scan_route == []
    assert saved.delivered == Sighting("person", request.position)


async def test_other_labels_are_ignored(make_mission, targets, operator, scan):
    targets.append(Target("tent", along(scan.scan_route, 0, 0.5)))
    await asyncio.wait_for(await start(make_mission(scan)), 5)
    saved = MissionState.load()
    assert saved.unanswered == [] and saved.rejected == []


async def test_a_resumed_scan_asks_the_unanswered_questions_again(make_mission, drone, targets, operator, scan):
    targets.append(Target("person", along(scan.scan_route, 0, 0.3)))
    task = await start(make_mission(scan))
    request = await operator.next_target()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    saved = MissionState.load()
    assert saved.unanswered == [request]
    assert distance_m(saved.scan_route[0], drone.position()) < 20

    task = await start(make_mission(saved))
    again = await operator.next_target()
    assert again.id == request.id and again.crop == request.crop and again.hits >= request.hits
    assert distance_m(again.position, request.position) < 1
    await operator.answer(again, True)
    await asyncio.wait_for(task, 5)
    assert MissionState.load().delivered == Sighting("person", again.position)


async def test_a_resume_after_deploying_delivers_before_scanning(make_mission, drone, operator, scan):
    route = list(scan.scan_route)
    scan.target = Sighting("person", along(route, 1, 0.5))
    scan.save()
    mission = make_mission(MissionState.load())
    await asyncio.wait_for(await start(mission), 5)
    assert distance_m(drone.gotos[0][0], scan.target.position) < 0.01
    assert drone.gotos[1][0] == drone.reached[0] == route[0]
    assert MissionState.load().delivered == scan.target


async def test_return_home_works_while_waiting_for_answers(make_mission, drone, gcs, targets, operator, scan):
    targets.append(Target("person", along(scan.scan_route, 0, 0.5)))
    task = await start(make_mission(scan))
    await until(lambda: drone.holds == 1)
    gcs.signal("return_home").set()
    await asyncio.wait_for(task, 5)
    assert not drone.in_air()
    assert MissionState.load().delivered is None


async def test_fly_until_returns_what_stopped_the_flight_or_none_if_it_finished():
    forever = asyncio.Event()
    assert await fly_until(asyncio.sleep(0, "landed"), forever.wait()) is None
    assert await fly_until(forever.wait(), asyncio.sleep(0, "button")) == "button"


@pytest.mark.parametrize("failing", ["flight", "stop"])
async def test_fly_until_raises_an_error_from_either_side_and_cancels_the_other(failing):
    cancelled = []

    async def fail():
        await asyncio.sleep(0)
        raise ValueError(failing)

    async def wait():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    with pytest.raises(ValueError, match=failing):
        await fly_until(*((fail(), wait()) if failing == "flight" else (wait(), fail())))
    assert cancelled == [True]


async def test_the_hiker_is_found_at_scan_speed_by_a_slow_detector_that_misses_and_makes_mistakes(
        make_mission, drone, targets, operator, scan):
    """Everything runs 10 times faster than real time, so the detector takes 276 ms of the drone's time."""
    drone._speedup = 10
    hiker = along(scan.scan_route, 0, 0.5)
    targets.append(Target("person", hiker))
    mission = make_mission(scan)
    mission.detector = FakeDetector(targets, miss_rate=0.2, false_rate=0.5, detect_s=0.0276, seed=1)
    task = await start(mission)
    found = False
    while not found:
        request = await operator.next_target()
        found = distance_m(request.position, hiker) < 11
        await operator.answer(request, found)
    await asyncio.wait_for(task, 10)
    assert distance_m(MissionState.load().delivered.position, hiker) < 11


async def test_two_targets_confirmed_in_the_same_frame_are_both_asked_about(make_mission, targets, operator, scan):
    middle = along(scan.scan_route, 0, 0.5)
    targets += [Target("person", Waypoint(middle.lat + north, middle.lon, 0.0)) for north in (0.00007, -0.00007)]
    mission = make_mission(scan)
    task = await start(mission)
    await until(lambda: len(mission.state.unanswered) == 2)
    first, second = await operator.next_target(), await operator.next_target()
    await operator.answer(first, False)
    await operator.answer(second, True)
    await asyncio.wait_for(task, 5)


class SightingScript:
    """Stands in for the detector and localizer, so a test can say where each frame sees people."""

    def __init__(self, mission, intrinsics):
        self._mission = mission
        self._intrinsics = intrinsics
        self._places = []
        mission.detector = mission.localizer = self

    async def detect(self, frame):
        return [Detection("person", self._confidence, self._box, frame) for _ in self._places]

    def locate(self, detection):
        return self._places.pop(0)

    async def see(self, *meters_north, confidence=0.9, middle=(15, 15), brightness=0):
        """Shows the mission a frame with a person at each place, seen with the middle of their box here."""
        self._places, self._confidence = [north(m) for m in meters_north], confidence
        x, y = middle
        self._box = (x - 5, y - 5, x + 5, y + 5)
        image = np.full((100, 100, 3), brightness, np.uint8)
        pose = Pose(Waypoint(36.0, -96.0, 48.0), 0.0, 0.0, 0.0, 0.0)
        await self._mission.look_for_hiker(Frame(image, 0.0, pose, self._intrinsics, 1))


def north(meters):
    return Waypoint(36.0 + meters / 111319.49, -96.0, 0.0)


@pytest.fixture
def mission(make_mission, scan):
    return make_mission(scan)


@pytest.fixture
def sightings(mission):
    return SightingScript(mission, BEVY_INTRINSICS)


async def test_a_waiting_target_is_the_average_of_every_sighting_of_it(mission, sightings):
    for meters in (0, 1, 2):
        await sightings.see(meters)
    [request] = mission.state.unanswered
    assert request.hits == 3 and distance_m(request.position, north(1)) < 0.01
    for meters in (6, 6, 9):
        await sightings.see(meters)
    assert mission.state.unanswered == [request]
    assert request.hits == 6 and distance_m(request.position, north(4)) < 0.01
    assert MissionState.load().unanswered == [request]


def brightness_of(crop):
    """Returns how bright the target is in its picture."""
    picture = cv2.imdecode(np.frombuffer(crop, np.uint8), cv2.IMREAD_GRAYSCALE)
    return picture[picture.shape[0] // 2, picture.shape[1] // 2]


async def test_a_waiting_target_is_pictured_by_the_sighting_closest_to_the_middle_of_its_frame(mission, sightings):
    for middle, brightness in (((50, 10), 20), ((50, 30), 40), ((20, 30), 60)):
        await sightings.see(0, middle=middle, brightness=brightness)
    [request] = mission.state.unanswered
    assert brightness_of(request.crop) == pytest.approx(40, abs=3)
    await sightings.see(0, middle=(50, 55), brightness=80)
    assert brightness_of(request.crop) == pytest.approx(80, abs=3)
    await sightings.see(0, middle=(50, 90), brightness=100, confidence=1.0)
    assert brightness_of(request.crop) == pytest.approx(80, abs=3)
    assert MissionState.load().unanswered == [request]


async def test_a_waiting_targets_confidence_is_the_average_of_every_sighting_of_it(mission, sightings):
    for confidence in (0.5, 0.7, 0.6):
        await sightings.see(0, confidence=confidence)
    [request] = mission.state.unanswered
    assert request.confidence == pytest.approx(0.6)
    await sightings.see(0, confidence=1.0)
    assert request.confidence == pytest.approx(0.7)


async def test_the_operator_sees_each_new_target_getting_confirmed(gcs, sightings):
    for places in ([0], [], [0], [0], [0]):
        await sightings.see(*places)
    assert [window["seen"]["person"] for window in gcs.reported("confirm_window")] == [
        [False, False, False, False, True],
        [False, False, False, True, False],
        [False, False, True, False, True],
        [False, True, False, True, True],
        [False, False, False, False, False],
    ]
    assert [window["checked"] for window in gcs.reported("confirm_window")] == [1, 2, 3, 4, 5]


async def test_deploying_goes_to_the_position_averaged_since_the_question_was_asked(mission, sightings, operator):
    for _ in range(3):
        await sightings.see(0)
    asking = asyncio.create_task(mission.ask_operator())
    request = await operator.next_target()
    for _ in range(3):
        await sightings.see(8)
    await operator.answer(request, True)
    await asyncio.wait_for(asking, 5)
    assert distance_m(mission.state.target.position, north(4)) < 0.01


async def test_a_sighting_only_moves_the_waiting_target_closest_to_it(mission, sightings):
    for _ in range(3):
        await sightings.see(0, 16)
    await sightings.see(10)
    near, far = sorted(mission.state.unanswered, key=lambda request: request.position.lat)
    assert near.hits == 3 and distance_m(near.position, north(0)) < 0.01
    assert far.hits == 4 and distance_m(far.position, north(14.5)) < 0.01


async def test_sightings_of_a_rejected_target_go_to_it_instead_of_its_neighbor_or_a_new_question(mission, sightings):
    for _ in range(3):
        await sightings.see(0, 16)
    near, far = sorted(mission.state.unanswered, key=lambda request: request.position.lat)
    mission.state.unanswered.remove(near)
    mission.state.rejected.append(near)
    for _ in range(3):
        await sightings.see(6)
    assert mission.state.unanswered == [far] and mission.state.rejected == [near]
    assert far.hits == 3 and distance_m(far.position, north(16)) < 0.01
    assert near.hits == 6 and distance_m(near.position, north(3)) < 0.01
    assert MissionState.load().rejected == [near]


async def test_a_map_that_cant_be_built_is_found_out_before_the_flight(make_mission, drone, scan, monkeypatch):
    mission = make_mission(scan)
    monkeypatch.setattr(mission.stitcher, "start", AsyncMock(side_effect=RuntimeError("no Docker")))
    with pytest.raises(RuntimeError, match="no Docker"):
        await mission.connect()
    await mission.disconnect()
    assert drone.takeoffs == []


@pytest.mark.parametrize("use_gcs,expected", [(True, BvGcs), (False, NullGcs)])
def test_the_dashboard_only_runs_with_the_gcs_on(drone, scan, use_gcs, expected):
    assert type(Suas2027(scan, FakePlatform(drone), FakeDetector([]), use_gcs).gcs._gcs) is expected


def test_the_dashboards_video_follows_the_platforms_settings(drone, scan):
    platform = FakePlatform(drone)
    platform.video = VideoSettings(max_fps=4)
    assert Suas2027(scan, platform, FakeDetector([])).gcs._gcs._video is platform.video


async def test_the_operator_is_shown_the_whole_flight(make_mission, gcs, targets, operator, scan):
    lap, route = list(scan.lap), list(scan.scan_route)
    targets.append(Target("person", along(route, 0, 0.3)))
    scan.laps_left = LAP_COUNT
    task = await start(make_mission(scan))
    request = await operator.next_target()
    await operator.answer(request, True)
    await asyncio.wait_for(task, 10)
    assert gcs.reported("mission_state") == ["takeoff", "lap", "scan", "deliver", "scan", "return", "landed"]
    assert len(gcs.reported("took_off")) == 1
    laps = gcs.reported("laps")
    assert laps[0] == {"done": 0, "total": LAP_COUNT} and laps[-1] == {"done": LAP_COUNT, "total": LAP_COUNT}
    assert gcs.reported("drop_point") == [asdict(request.position)]
    assert gcs.reported("delivered") == [True]
    assert [Path(path).exists() for path in gcs.reported("map")] == [True]
    looking = [i for i, (name, value) in enumerate(gcs.reports) if name == "confirm_window" and value]
    assert looking[-1] < gcs.reports.index(("mission_state", "deliver"))
    assert gcs.reported("confirm_window")[-1] is None
    flown = {phase: [p for p in gcs.progress if p["phase"] == phase] for phase in ("lap", "scan")}
    assert flown["lap"][0]["route"] == [asdict(point) for point in lap * LAP_COUNT + [lap[0]]]
    assert flown["scan"][0]["route"] == [asdict(point) for point in route]
    assert (flown["lap"][0]["speed"], flown["scan"][0]["speed"]) == (LAP_SPEED, SCAN_SPEED)


async def test_the_operator_is_told_when_the_drone_holds_for_their_answers(make_mission, gcs, targets, operator, scan):
    targets.append(Target("person", along(scan.scan_route, 0, 0.5)))
    task = await start(make_mission(scan))
    request = await operator.next_target()
    await until(lambda: gcs.reported("mission_state")[-1] == "wait")
    await operator.answer(request, False)
    gcs.signal("return_home").set()
    await asyncio.wait_for(task, 5)
    assert gcs.reported("mission_state") == ["takeoff", "scan", "wait", "return", "landed"]
    assert gcs.reported("delivered") == gcs.reported("drop_point") == []


async def test_with_the_gcs_off_the_whole_scan_is_flown_before_delivering(make_mission, drone, gcs, targets, scan):
    route = list(scan.scan_route)
    targets.append(Target("person", along(route, 0, 0.3)))
    mission = make_mission(scan, use_gcs=False)
    await asyncio.wait_for(await start(mission), 10)
    assert gcs.requests == []
    assert drone.reached == route
    to_start, drop = drone.gotos
    assert to_start == (route[0], TRANSIT_SPEED, SCAN_TOLERANCE)
    assert distance_m(drop[0], targets[0].position) < 2
    assert [action[1:] for action in mission.platform.payload.log] == [("release", PAYLOAD_SLOT)]
    assert distance_m(MissionState.load().delivered.position, targets[0].position) < 2
    assert not drone.in_air()


async def test_with_the_gcs_off_and_nothing_found_it_flies_home_without_a_drop(make_mission, drone, scan):
    mission = make_mission(scan, use_gcs=False)
    await asyncio.wait_for(await start(mission), 10)
    assert mission.platform.payload.log == []
    assert MissionState.load().delivered is None
    assert not drone.in_air()


async def test_with_the_gcs_off_the_target_seen_most_often_is_picked_even_after_a_resume(make_mission, scan):
    scan.scan_route = WaypointSequence()
    first = make_mission(scan, use_gcs=False)
    sightings = SightingScript(first, BEVY_INTRINSICS)
    for seen in ([0], [0], [0], [0, 40], [40], [40], [40], [40], [80], [80], [80]):
        await sightings.see(*seen)
    assert [request.hits for request in first.state.unanswered] == [4, 5, 3]
    resumed = make_mission(MissionState.load(), use_gcs=False)
    await resumed.find_target(TRANSIT_SPEED, SCAN_SPEED, SCAN_TOLERANCE)
    assert distance_m(resumed.state.target.position, north(40)) < 0.01
    assert resumed.state.unanswered == []
