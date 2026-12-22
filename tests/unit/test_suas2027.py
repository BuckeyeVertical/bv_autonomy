import asyncio

import pytest

from bv_autonomy import paths
from bv_autonomy.components.drone import PilotTookOver
from bv_autonomy.components.platform import FakePlatform
from bv_autonomy.missions.suas2027 import MissionState, Suas2027, sites
from bv_autonomy.missions.suas2027.suas2027 import LAP_COUNT, LAP_SPEED, LAP_TOLERANCE
from bv_autonomy.types import WaypointSequence

MAX_WAYPOINT_MISS_M = 30.48


@pytest.fixture
def lap(site):
    return site.laps


@pytest.fixture
def make_mission(drone, gcs):
    """Builds 2027 missions on a fake platform with a recording GCS."""
    def make(state):
        mission = Suas2027(state, FakePlatform(drone))
        mission.gcs = gcs
        return mission

    return make


async def test_flies_every_lap_back_to_its_start_then_lands(make_mission, drone, lap):
    await asyncio.wait_for(make_mission(MissionState.new(lap)).start(), 5)
    assert drone.takeoffs == [lap[0].alt]
    assert drone.reached == lap * LAP_COUNT + [lap[0]]
    assert drone.flights == [(LAP_SPEED, LAP_TOLERANCE)]
    assert MissionState.load() == MissionState(lap=lap, laps_left=0, returning=True)
    assert not drone.in_air()


@pytest.mark.parametrize("extra_points,laps_left", [(0, 3), (1, 2)])
async def test_a_lap_counts_once_the_drone_is_back_at_its_start(make_mission, drone, lap, monkeypatch,
                                                                extra_points, laps_left):
    async def fly_part(route, speed, tolerance, on_progress):
        for reached in range(len(lap) + extra_points + 1):
            on_progress(reached)
        raise RuntimeError("pilot took over")

    monkeypatch.setattr(drone, "fly_mission", fly_part)
    state = MissionState(lap=lap, laps_left=3)
    state.save()
    with pytest.raises(RuntimeError):
        await make_mission(state).start()
    assert MissionState.load().laps_left == laps_left


async def test_resuming_restarts_the_lap_it_was_on(make_mission, drone, gcs, lap):
    task = asyncio.create_task(make_mission(MissionState(lap=lap, laps_left=3)).start())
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
    task = asyncio.create_task(make_mission(MissionState(lap=lap, laps_left=5)).start())
    await gcs.wait_reached(2)
    gcs.signal("end_laps").set()
    await asyncio.wait_for(task, 5)
    assert len(drone.reached) < len(lap) * 5
    assert drone.holds == 1
    assert MissionState.load().laps_left == 0
    assert not drone.in_air()


async def test_return_home_stops_laps_and_a_resume_stays_down(make_mission, drone, gcs, lap):
    task = asyncio.create_task(make_mission(MissionState(lap=lap, laps_left=5)).start())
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


@pytest.mark.parametrize("resume", [False, True])
async def test_main_flies_the_picked_lap_or_the_saved_one(drone, lap, monkeypatch, resume):
    from bv_autonomy.missions.suas2027 import __main__ as entry

    picked = WaypointSequence(reversed(lap))
    saved = MissionState(lap=lap, laps_left=1)
    saved.save()
    old_log = paths.SUAS2027_OUTPUT / "logs" / "last_run.log"
    old_log.parent.mkdir(parents=True)
    old_log.write_text("")
    calls = []

    class StandInMission:
        def __init__(self, state, platform):
            assert state == MissionState.load() == (saved if resume else MissionState.new(picked))

        async def connect(self, resuming):
            assert resuming is resume
            calls.append("connected")

        async def start(self):
            calls.append("started")

        async def disconnect(self):
            calls.append("disconnected")

    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    monkeypatch.setattr(entry, "SITE", sites.Site(laps={"a": lap, "b": picked}))
    monkeypatch.setattr(entry, "SimPlatform", lambda: FakePlatform(drone))
    monkeypatch.setattr(entry, "Suas2027", StandInMission)
    await entry.main(lap=None if resume else "b", resume=resume)
    assert calls == ["connected", "started", "disconnected"]
    assert old_log.exists() is resume


async def test_a_pilot_takeover_stops_the_mission_and_keeps_the_lap(make_mission, drone, gcs, lap):
    task = asyncio.create_task(make_mission(MissionState(lap=lap, laps_left=3)).start())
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
        await asyncio.wait_for(make_mission(MissionState(lap=lap, laps_left=1)).start(), 5)
    assert drone.holds == 0
    assert MissionState.load().returning
