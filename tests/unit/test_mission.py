import asyncio
import logging
from dataclasses import asdict
from unittest.mock import AsyncMock

import pytest

from bv_autonomy.components.camera.bevy_camera import BEVY_INTRINSICS
from bv_autonomy.components.detector import FakeDetector
from bv_autonomy.components.drone import PilotTookOver
from bv_autonomy.components.gcs import NullGcs
from bv_autonomy.components.platform import FakePlatform, Platform
from bv_autonomy.missions.suas2026 import MissionState, Site
from bv_autonomy.missions.suas2026.suas2026 import LAP_SPEED, MIN_BATTERY
from bv_autonomy.types import VideoSettings, WaypointSequence


def fly_in_main(entry, monkeypatch, site, platform):
    """Makes main fly this site and platform, whichever site and platform it's set to, and answers its start prompt."""
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    for name, value in vars(entry.sites).items():
        if isinstance(value, Site):
            monkeypatch.setattr(entry.sites, name, site)
    for name, value in vars(entry).items():
        if isinstance(value, type) and issubclass(value, Platform):
            monkeypatch.setattr(entry, name, lambda: platform)


def laps_only(site):
    """Returns a new state with no scan, for tests of laps alone."""
    return MissionState(lap_route=MissionState.new(site, BEVY_INTRINSICS).lap_route, scan_route=WaypointSequence())


async def test_fresh_run_flies_full_route_and_reports_progress(make_mission, drone, gcs):
    mission = make_mission()
    expected = list(mission.state.lap_route)
    scan = list(mission.state.scan_route)
    await asyncio.wait_for(mission.start(), 2)
    assert drone.takeoffs == [expected[0].alt]
    assert drone.reached == expected + scan
    assert mission.state == MissionState.load() == MissionState(lap_route=[], scan_route=[], returning=True)
    route = [asdict(point) for point in expected]
    assert [p for p in gcs.progress if p["phase"] == "lap"] == [
        {"phase": "lap", "route": route, "completed": i, "speed": LAP_SPEED} for i in range(len(expected) + 1)]


async def test_cancel_and_resume_in_air_has_no_repeats_or_gaps(make_mission, drone, gcs):
    mission = make_mission()
    laps, scan = list(mission.state.lap_route), list(mission.state.scan_route)
    task = asyncio.create_task(mission.start())
    await gcs.wait_reached(2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert drone.holds == 1
    assert drone._target is None
    assert gcs.reports[-1] == ("mission_state", "aborted")
    saved = MissionState.load()
    assert saved.lap_route == laps[len(drone.reached):]
    assert saved.scan_route == scan
    assert drone.in_air()
    resumed = make_mission(saved)
    resumed.preflight_checks(resuming=True)
    await asyncio.wait_for(resumed.start(), 2)
    assert drone.takeoffs == [laps[0].alt]
    assert drone.reached == laps + scan
    assert MissionState.load() == MissionState(lap_route=[], scan_route=[], returning=True)


async def test_ground_resume_takes_off_and_flies_only_remaining_points(make_mission, drone, site):
    remaining = WaypointSequence(MissionState.new(site, BEVY_INTRINSICS).lap_route[3:])
    MissionState(lap_route=remaining, scan_route=WaypointSequence()).save()
    mission = make_mission(MissionState.load())
    await asyncio.wait_for(mission.start(), 2)
    assert drone.takeoffs == [site.laps[0].alt]
    assert drone.reached == remaining
    assert MissionState.load().lap_route == []


async def test_empty_laps_skip_flight_and_reports(make_mission, gcs, drone):
    mission = make_mission(MissionState(lap_route=WaypointSequence(), scan_route=WaypointSequence()))
    await mission.laps(mission.state.lap_route, 20, 1)
    assert gcs.reports == []
    assert drone.flight_tasks == []


async def test_state_is_saved_after_each_reached_point(make_mission, drone, gcs, site, monkeypatch):
    mission = make_mission(laps_only(site))
    full = list(mission.state.lap_route)
    save = MissionState.save
    snapshots = []

    def save_and_check(state):
        save(state)
        snapshot = MissionState.load().lap_route
        assert snapshot == full[len(drone.reached):]
        snapshots.append(snapshot)

    monkeypatch.setattr(MissionState, "save", save_and_check)
    task = asyncio.create_task(mission.start())
    await gcs.wait_reached(2)
    assert not task.done()
    assert MissionState.load().lap_route == full[2:]
    await asyncio.wait_for(task, 2)
    assert snapshots == [full[i:] for i in range(len(full) + 1)] + [[]]


async def test_end_laps_holds_and_saves_empty_route(make_mission, drone, gcs, site):
    mission = make_mission(laps_only(site))
    full = list(mission.state.lap_route)
    task = asyncio.create_task(mission.start())
    await gcs.wait_reached(2)
    gcs.signal("end_laps").set()
    await asyncio.wait_for(task, 2)
    assert 0 < len(drone.reached) < len(full)
    assert drone.holds == 1
    assert MissionState.load().lap_route == []


async def test_stale_end_laps_signal_is_cleared(make_mission, drone, gcs, site):
    mission = make_mission(laps_only(site))
    full = list(mission.state.lap_route)
    gcs.signal("end_laps").set()
    await asyncio.wait_for(mission.start(), 2)
    assert not gcs.signal("end_laps").is_set()
    assert drone.reached == full
    assert drone.holds == 0


async def test_error_mid_lap_holds_reports_abort_and_reraises(make_mission, drone, gcs, monkeypatch):
    mission = make_mission()
    error = RuntimeError("flight failed")

    async def fail(route, speed, tolerance, on_progress):
        on_progress(0)
        await drone.goto(route[0])
        on_progress(1)
        raise error

    monkeypatch.setattr(drone, "fly_mission", fail)
    with pytest.raises(RuntimeError) as raised:
        await mission.start()
    assert raised.value is error
    assert drone.holds == 1
    assert gcs.reports[-1] == ("mission_state", "aborted")
    assert MissionState.load().lap_route == MissionState.new(mission.site, BEVY_INTRINSICS).lap_route[1:]


async def test_cancellation_awaits_lap_child_tasks(make_mission, drone, gcs):
    mission = make_mission()
    before = asyncio.all_tasks()
    task = asyncio.create_task(mission.start())
    await gcs.wait_reached(2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    children = asyncio.all_tasks() - before - {task}
    assert not children


async def test_ground_failure_does_not_hold_and_reraises(make_mission, drone, gcs, monkeypatch):
    mission = make_mission()
    error = RuntimeError("takeoff rejected")
    monkeypatch.setattr(drone, "takeoff", AsyncMock(side_effect=error))
    with pytest.raises(RuntimeError) as raised:
        await mission.start()
    assert raised.value is error
    assert drone.holds == 0
    assert gcs.reports[-1] == ("mission_state", "aborted")


@pytest.mark.parametrize("air,armed,battery,message", [
    (True, True, 1.0, "already flying"),
    (False, True, 1.0, "already armed"),
    (False, False, MIN_BATTERY - 0.01, "battery"),
])
def test_preflight_refuses_unsafe_start(make_mission, drone, monkeypatch, air, armed, battery, message):
    monkeypatch.setattr(drone, "in_air", lambda: air)
    monkeypatch.setattr(drone, "is_armed", lambda: armed)
    monkeypatch.setattr(drone, "battery", lambda: battery)
    with pytest.raises(RuntimeError, match=message):
        make_mission().preflight_checks()


def test_resuming_allows_armed_airborne_drone(make_mission, drone, monkeypatch):
    monkeypatch.setattr(drone, "in_air", lambda: True)
    monkeypatch.setattr(drone, "is_armed", lambda: True)
    make_mission().preflight_checks(resuming=True)


def test_resuming_still_refuses_low_battery(make_mission, drone, monkeypatch):
    monkeypatch.setattr(drone, "battery", lambda: MIN_BATTERY - 0.01)
    with pytest.raises(RuntimeError, match="battery"):
        make_mission().preflight_checks(resuming=True)


def test_preflight_accepts_exact_minimum_battery(make_mission, drone, monkeypatch):
    monkeypatch.setattr(drone, "battery", lambda: MIN_BATTERY)
    make_mission().preflight_checks()


async def test_connect_readies_the_payload_before_preflight(make_mission, drone, gcs, monkeypatch):
    mission = make_mission()
    calls = []

    async def connect():
        calls.append("drone")

    async def start():
        calls.append("gcs")

    async def ready_payload():
        calls.append("payload")

    monkeypatch.setattr(drone, "connect", connect)
    monkeypatch.setattr(mission.platform.payload, "start", ready_payload)
    monkeypatch.setattr(gcs, "start", start)
    monkeypatch.setattr(mission, "preflight_checks", lambda resuming: calls.append(resuming))
    await mission.connect(resuming=True)
    assert calls == ["drone", "payload", "gcs", True]


@pytest.mark.parametrize("resume", [False, True])
async def test_main_saves_selected_state_before_connect(site, drone, monkeypatch, resume):
    from bv_autonomy.missions.suas2026 import __main__ as entry

    old = MissionState(lap_route=WaypointSequence(site.laps[1:]), scan_route=WaypointSequence())
    old.save()
    expected = old if resume else MissionState.new(site, BEVY_INTRINSICS)
    calls = []

    class StandInMission:
        def __init__(self, selected_site, state, platform, record):
            assert platform.drone is drone
            assert selected_site is site
            assert state == expected
            assert MissionState.load() == expected
            calls.append("constructed")

        async def connect(self, resuming):
            assert resuming is resume
            assert MissionState.load() == expected
            calls.append("connected")

        async def start(self):
            calls.append("started")

        async def disconnect(self):
            calls.append("disconnected")

    fly_in_main(entry, monkeypatch, site, FakePlatform(drone))
    monkeypatch.setattr(entry, "Suas2026", StandInMission)
    await entry.main(resume=resume, record=False)
    assert calls == ["constructed", "connected", "started", "disconnected"]


async def test_mission_ends_by_returning_home_and_landing(make_mission, drone, gcs):
    mission = make_mission()
    await asyncio.wait_for(mission.start(), 2)
    assert gcs.reported("mission_state") == ["takeoff", "lap", "scan", "return", "landed"]
    assert not drone.in_air()
    assert not drone.is_armed()
    home = drone.home()
    assert abs(drone.position().lat - home.lat) < 1e-6 and abs(drone.position().lon - home.lon) < 1e-6


async def test_resume_after_everything_is_flown_just_returns_home(make_mission, drone, gcs):
    await drone.arm()
    await drone.takeoff(20)
    mission = make_mission(MissionState(lap_route=WaypointSequence(), scan_route=WaypointSequence()))
    mission.preflight_checks(resuming=True)
    await asyncio.wait_for(mission.start(), 2)
    assert drone.takeoffs == [20]
    assert drone.reached == []
    assert not drone.in_air()


@pytest.mark.parametrize("resume", [False, True])
async def test_a_fresh_run_archives_the_last_runs_outputs_and_a_resume_keeps_them(site, drone, monkeypatch, resume):
    from bv_autonomy import paths
    from bv_autonomy.missions.suas2026 import __main__ as entry

    frame = paths.SUAS2026_OUTPUT / "stitching" / "frames" / "row0_0.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_text("jpeg")
    MissionState(lap_route=WaypointSequence(), scan_route=WaypointSequence()).save()

    class StandInMission:
        def __init__(self, selected_site, state, platform, record):
            pass

        async def connect(self, resuming):
            pass

        async def start(self):
            pass

        async def disconnect(self):
            pass

    fly_in_main(entry, monkeypatch, site, FakePlatform(drone))
    monkeypatch.setattr(entry, "Suas2026", StandInMission)
    await entry.main(resume=resume, record=False)
    assert frame.exists() is resume
    assert bool(list((paths.SUAS2026_OUTPUT / "old").glob("*/stitching/frames/row0_0.jpg"))) is not resume


def test_the_map_is_written_under_the_missions_stitching_folder(site, drone):
    from bv_autonomy import paths
    from bv_autonomy.missions.suas2026 import Suas2026

    mission = Suas2026(site, MissionState.new(site, BEVY_INTRINSICS), FakePlatform(drone))
    assert mission.stitcher._output_dir == paths.SUAS2026_OUTPUT / "stitching"


def test_the_dashboards_video_follows_the_platforms_settings(site, drone):
    from bv_autonomy.missions.suas2026 import Suas2026

    platform = FakePlatform(drone)
    platform.video = VideoSettings(max_fps=4)
    assert Suas2026(site, MissionState.new(site, BEVY_INTRINSICS), platform).gcs._gcs._video is platform.video


async def test_main_disconnects_even_when_the_mission_fails(site, drone, monkeypatch):
    from bv_autonomy.missions.suas2026 import __main__ as entry

    calls = []

    class FailingMission:
        def __init__(self, selected_site, state, platform, record):
            pass

        async def connect(self, resuming):
            calls.append("connected")

        async def start(self):
            raise RuntimeError("PX4 switched to HOLD")

        async def disconnect(self):
            calls.append("disconnected")

    fly_in_main(entry, monkeypatch, site, FakePlatform(drone))
    monkeypatch.setattr(entry, "Suas2026", FailingMission)
    with pytest.raises(RuntimeError):
        await entry.main(resume=False, record=False)
    assert calls == ["connected", "disconnected"]


@pytest.mark.parametrize("always,asked,recorded", [(True, False, True), (False, True, True), (False, False, False)])
async def test_a_run_is_recorded_when_asked_or_when_the_platform_always_is(site, drone, monkeypatch, always, asked,
                                                                           recorded):
    from bv_autonomy import paths
    from bv_autonomy.missions.suas2026 import __main__ as entry

    platform = FakePlatform(drone)
    platform.always_record = always
    fly_in_main(entry, monkeypatch, site, platform)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    mission = "bv_autonomy.missions.suas2026.suas2026"
    monkeypatch.setattr(f"{mission}.LtdetrDetector", lambda thresholds: FakeDetector([]))
    monkeypatch.setattr(f"{mission}.BvGcs", lambda drone, camera, video: NullGcs())
    await entry.main(resume=False, record=asked)
    assert (paths.SUAS2026_OUTPUT / "bags" / "flight_1.mcap").exists() is recorded


@pytest.mark.parametrize("answer", ["", "n", "yes please"])
async def test_main_only_starts_when_the_operator_answers_y(site, drone, monkeypatch, answer):
    from bv_autonomy.missions.suas2026 import __main__ as entry

    calls = []

    class StandInMission:
        def __init__(self, selected_site, state, platform, record):
            pass

        async def connect(self, resuming):
            calls.append("connected")

        async def start(self):
            calls.append("started")

        async def disconnect(self):
            calls.append("disconnected")

    fly_in_main(entry, monkeypatch, site, FakePlatform(drone))
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)
    monkeypatch.setattr(entry, "Suas2026", StandInMission)
    await entry.main(resume=False, record=False)
    assert calls == ["connected", "disconnected"]


async def test_mission_disconnect_stops_its_parts_and_the_platform(make_mission, drone, gcs, monkeypatch):
    mission = make_mission()
    await mission.connect()
    stopped = []
    monkeypatch.setattr(gcs, "stop", AsyncMock(side_effect=lambda: stopped.append("gcs")))
    monkeypatch.setattr(mission.detector, "stop", AsyncMock(side_effect=lambda: stopped.append("detector")))
    monkeypatch.setattr(mission.stitcher, "stop", AsyncMock(side_effect=lambda: stopped.append("stitcher")))
    monkeypatch.setattr(mission.platform, "stop", AsyncMock(side_effect=lambda: stopped.append("platform")))
    await mission.disconnect()
    assert stopped == ["gcs", "detector", "stitcher", "platform"]


async def test_a_failing_stop_still_stops_everything_after_it(make_mission, drone, gcs, monkeypatch, caplog):
    mission = make_mission()
    await mission.connect()
    error = RuntimeError("dashboard socket broke")
    stopped = []

    async def broken_stop():
        raise error

    def recording(name):
        async def stop():
            stopped.append(name)
        return stop

    monkeypatch.setattr(gcs, "stop", broken_stop)
    monkeypatch.setattr(mission.detector, "stop", recording("detector"))
    monkeypatch.setattr(mission.stitcher, "stop", recording("stitcher"))
    monkeypatch.setattr(mission.platform, "stop", recording("platform"))
    with pytest.raises(RuntimeError) as raised:
        await mission.disconnect()
    assert raised.value is error
    assert stopped == ["detector", "stitcher", "platform"]
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)


async def test_a_pilot_takeover_stops_the_mission_without_commanding_the_drone(make_mission, drone, gcs):
    task = asyncio.create_task(make_mission().start())
    await gcs.wait_reached(2)
    drone.take_over()
    with pytest.raises(PilotTookOver):
        await asyncio.wait_for(task, 2)
    assert drone.holds == 0
    assert drone.in_air()
    assert gcs.reports[-1] == ("mission_state", "aborted")
