import asyncio
import logging
from contextlib import suppress

import numpy as np
import pytest
import pytest_asyncio

from bv_autonomy import paths
from bv_autonomy.components.camera.bevy_camera import BEVY_INTRINSICS
from bv_autonomy.components.detector import FakeDetector
from bv_autonomy.components.drone import FakeDrone
from bv_autonomy.components.gcs import NullGcs
from bv_autonomy.components.platform import FakePlatform
from bv_autonomy.components.recorder import FakeRecorder
from bv_autonomy.components.stitcher import FakeStitcher
from bv_autonomy.missions import base
from bv_autonomy.missions.suas2026 import MissionState, Site, Suas2026
from bv_autonomy.missions.suas2027 import MissionState as MissionState2027
from bv_autonomy.types import Answer, Frame, Intrinsics, Pose, Waypoint, WaypointSequence


class RecordingGcs(NullGcs):
    """Remembers what it's told. The operator gives the same answer every time, or never does if the question has
    no time limit.
    """

    def __init__(self):
        super().__init__()
        self.reports = []
        self.requests = []
        self.answer = None
        self.changed = asyncio.Event()

    def report(self, name, value):
        self.reports.append((name, value))
        self.changed.set()

    async def ask(self, requests, timeout, rejected=()):
        if not timeout:
            await asyncio.Event().wait()
        [request] = requests
        self.requests.append((request, timeout))
        return None if self.answer is None else Answer(request, self.answer)

    def reported(self, wanted):
        """Returns every value reported under a name, oldest first."""
        return [value for name, value in self.reports if name == wanted]

    @property
    def progress(self):
        return self.reported("path_progress")

    async def wait_reached(self, reached):
        async def until_reached():
            while not any(p["completed"] >= reached for p in self.progress):
                self.changed.clear()
                await self.changed.wait()

        await asyncio.wait_for(until_reached(), 2)


class RecordingDrone(FakeDrone):
    def __init__(self, home):
        super().__init__(home, speedup=1000, battery_drain_per_s=0)
        self.takeoffs = []
        self.holds = 0
        self.held_at = []
        self.reached = []
        self.flight_tasks = []
        self.gotos = []
        self.flights = []

    async def takeoff(self, alt):
        self.takeoffs.append(alt)
        await super().takeoff(alt)

    async def hold(self):
        self.holds += 1
        await super().hold()
        self.held_at.append(self.position())

    async def goto(self, point, speed=None, tolerance=1.0):
        self.gotos.append((point, speed, tolerance))
        await super().goto(point, speed, tolerance)

    async def fly_mission(self, route, speed=None, tolerance=1.0, on_progress=None):
        self.flight_tasks.append(asyncio.current_task())
        self.flights.append((speed, tolerance))

        def record(reached):
            if reached:
                self.reached.append(route[reached - 1])
            if on_progress:
                on_progress(reached)

        await super().fly_mission(route, speed, tolerance, record)


@pytest.fixture(autouse=True)
def isolate_paths(tmp_path, monkeypatch):
    state_path = tmp_path / "state" / "mission_state.json"
    monkeypatch.setattr(paths, "SUAS2026_STATE", state_path)
    monkeypatch.setattr(paths, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(paths, "SUAS2026_OUTPUT", tmp_path / "output" / "suas2026")
    monkeypatch.setattr(base.MissionState, "path", state_path, raising=False)
    monkeypatch.setattr(MissionState, "path", state_path)
    state_path_2027 = tmp_path / "state" / "mission_state_2027.json"
    monkeypatch.setattr(paths, "SUAS2027_STATE", state_path_2027)
    monkeypatch.setattr(paths, "SUAS2027_OUTPUT", tmp_path / "output" / "suas2027")
    monkeypatch.setattr(MissionState2027, "path", state_path_2027)


@pytest.fixture(autouse=True)
def remove_log_handlers():
    """Undoes start_logging after a test that calls it."""
    root = logging.getLogger()
    before, level = root.handlers[:], root.level
    yield
    for handler in [handler for handler in root.handlers if handler not in before]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)


@pytest_asyncio.fixture(autouse=True)
async def clean_background_tasks():
    before = asyncio.all_tasks()
    yield
    pending = [task for task in asyncio.all_tasks() - before
               if task is not asyncio.current_task() and not task.done()]
    for task in pending:
        task.cancel()
    for task in pending:
        with suppress(asyncio.CancelledError):
            await task


@pytest.fixture
def site(tmp_path):
    return Site(
        laps=WaypointSequence([
            Waypoint(36.0, -96.0, 10),
            Waypoint(36.001, -96.0, 10),
            Waypoint(36.001, -95.999, 10),
        ]),
        scan_area=WaypointSequence.at_alt(0.0, [
            (36.0002, -96.0020),
            (36.0002, -96.0002),
            (36.0012, -96.0002),
            (36.0012, -96.0020),
        ]),
        terrain_map=tmp_path / "terrain.tif",
    )


@pytest.fixture
def gcs():
    return RecordingGcs()


@pytest_asyncio.fixture
async def drone(site):
    drone = RecordingDrone(site.laps[0])
    await drone.connect()
    return drone


@pytest.fixture
def targets():
    """The targets the fake camera and detector can see."""
    return []


@pytest.fixture
def make_mission(site, drone, gcs, targets, tmp_path):
    """Builds missions on a fake platform, with fakes in place of whichever detector, stitcher and GCS they use."""
    small = Intrinsics(width=100, height=100, fx=100, fy=100, cx=50, cy=50, dist=np.zeros(5))
    platform = FakePlatform(drone, targets, small, fps=50)

    def make(state=None):
        mission = Suas2026(site, state if state is not None else MissionState.new(site, BEVY_INTRINSICS), platform)
        mission.detector = FakeDetector(targets)
        mission.stitcher = FakeStitcher(tmp_path / "map", keep_every=1)
        mission.gcs = gcs
        mission.recorder = FakeRecorder()
        return mission

    return make


@pytest.fixture
def frame():
    return Frame(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        time=12.0,
        pose=Pose(Waypoint(0, 0, 20), 0, 0, 0, 12.0),
        intrinsics=Intrinsics(width=100, height=100, fx=100, fy=100, cx=50, cy=50, dist=np.zeros(5)),
        sequence=1,
    )
