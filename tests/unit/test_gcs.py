import asyncio
import logging
import time
from unittest.mock import AsyncMock

import aiohttp
import cv2
import numpy as np
import pytest
import pytest_asyncio

from bv_autonomy.components.camera import FakeCamera
from bv_autonomy.components.gcs import BvGcs, NullGcs, bv_gcs
from bv_autonomy.types import Answer, ApprovalRequest, Pose, VideoSettings, Waypoint


class Page:
    """Stands in for the dashboard open in a browser."""

    def __init__(self, client, url):
        self._client = client
        self._url = url
        self._ws = None

    async def open(self):
        self._ws = await self._client.ws_connect(f"{self._url}/ws")

    async def until(self, ready):
        """Returns the first state the server sends that's ready."""
        async def receive():
            while not ready(state := await self._ws.receive_json()):
                pass
            return state

        return await asyncio.wait_for(receive(), 2)

    async def press(self, button):
        await self._ws.send_json({"type": "press", "button": button})

    async def answer(self, target, approved):
        await self._ws.send_json({"type": "answer", "target": target["id"], "approved": approved})

    async def take_back(self, target):
        await self.answer(target, None)

    async def get(self, path):
        async with self._client.get(self._url + path) as response:
            return response.status, response.content_type, await response.read()

    def lose_connection(self):
        self._ws._response.connection.transport.abort()

    async def until_closed(self):
        async def receive():
            while not self._ws.closed:
                await self._ws.receive()

        await asyncio.wait_for(receive(), 2)


@pytest_asyncio.fixture
async def camera(drone, frame):
    camera = FakeCamera(drone, intrinsics=frame.intrinsics, fps=100)
    await camera.start()
    yield camera
    await camera.stop()


@pytest_asyncio.fixture
async def server(drone, camera, tmp_path, request):
    video = getattr(request, "param", VideoSettings(width=40))
    server = BvGcs(drone, camera, video, host="127.0.0.1", port=0, web_dist=tmp_path)
    await server.start()
    yield server
    await server.stop()


@pytest_asyncio.fixture
async def new_page(server):
    async with aiohttp.ClientSession() as client:
        yield lambda: Page(client, f"http://127.0.0.1:{server._runner.addresses[0][1]}")


@pytest_asyncio.fixture
async def page(new_page):
    page = new_page()
    await page.open()
    return page


@pytest.fixture
def hiker():
    return ApprovalRequest("person", Waypoint(36, -96, 0), 0.9, b"hiker-jpeg", hits=3)


@pytest.fixture
def bush():
    return ApprovalRequest("person", Waypoint(36.001, -96, 0), 0.6, b"bush-jpeg", hits=4)


@pytest.fixture
def waiting(page):
    """Returns a function that waits for the page to show this many targets, and returns them."""
    async def shown(count):
        return (await page.until(lambda state: len(state["targets"]) == count))["targets"]

    return shown


async def test_a_page_gets_everything_reported_so_far_however_late_it_opens(server, new_page):
    server.report("mission_state", "takeoff")
    server.report("mission_state", "lap")
    server.report("path_progress", {"phase": "lap", "completed": 2})
    first, second = new_page(), new_page()
    await first.open()
    await second.open()
    for page in (first, second):
        state = await page.until(lambda state: True)
        assert state["mission_state"] == "lap"
        assert state["path_progress"] == {"phase": "lap", "completed": 2}
    server.report("mission_state", "scan")
    for page in (first, second):
        await page.until(lambda state: state["mission_state"] == "scan")


async def test_the_page_follows_the_drone(page, drone):
    home = drone.home()
    state = await page.until(lambda state: True)
    assert (state["drone"]["lat"], state["drone"]["lon"]) == (home.lat, home.lon)
    assert state["home"] == {"lat": home.lat, "lon": home.lon, "alt": 0}
    assert (state["drone"]["speed"], state["drone"]["pilot_in_control"]) == (0, False)
    await drone.arm()
    await drone.takeoff(20)
    flying = asyncio.create_task(drone.goto(Waypoint(home.lat, home.lon + 0.1, 20), speed=2))
    state = await page.until(lambda state: state["drone"]["speed"] > 0)
    assert state["drone"]["alt"] == pytest.approx(20, abs=1)
    assert state["drone"]["heading"] == pytest.approx(90, abs=1)
    assert state["drone"]["battery"] == drone.battery()
    flying.cancel()


async def test_the_page_knows_when_the_pilot_has_the_drone(page, drone):
    await page.until(lambda state: not state["drone"]["pilot_in_control"])
    drone.take_over()
    await page.until(lambda state: state["drone"]["pilot_in_control"])


async def test_the_page_can_tell_how_long_ago_the_drone_was_last_heard_from(page, drone, monkeypatch):
    state = await page.until(lambda state: True)
    assert state["now"] - state["drone"]["last_heard"] < 0.1
    silent = Pose(drone.position(), 0, 0, 0, time.monotonic() - 60)
    monkeypatch.setattr(drone, "pose", lambda: silent)
    state = await page.until(lambda state: state["now"] - state["drone"]["last_heard"] > 1)
    assert state["now"] - state["drone"]["last_heard"] == pytest.approx(60, abs=1)


@pytest.mark.parametrize("button", ["end_laps", "return_home", "one_a_later_mission_adds"])
async def test_a_button_looks_pressed_from_when_the_mission_is_told_until_it_makes_it_ready_again(server, page, button):
    assert not server.signal(button).is_set()
    await page.press(button)
    await asyncio.wait_for(server.signal(button).wait(), 2)
    await page.until(lambda state: state["pressed"] == [button])
    server.signal(button).clear()
    await page.until(lambda state: state["pressed"] == [])


@pytest.mark.parametrize("approved", [True, False])
async def test_the_operators_answer_reaches_the_mission(server, page, waiting, hiker, approved):
    asking = asyncio.create_task(server.ask([hiker], timeout=0))
    [target] = await waiting(1)
    picture = target.pop("picture")
    assert target == {"id": hiker.id, "label": "person", "position": {"lat": 36, "lon": -96, "alt": 0},
                      "confidence": 0.9, "hits": 3}
    assert await page.get(picture) == (200, "image/jpeg", b"hiker-jpeg")

    await page.answer(target, approved)
    assert await asyncio.wait_for(asking, 2) == Answer(hiker, approved)
    await waiting(0)
    status, _, _ = await page.get(picture)
    assert status == 404


async def test_the_operator_can_answer_about_any_of_the_targets(server, page, waiting, hiker, bush):
    asking = asyncio.create_task(server.ask([bush, hiker], timeout=0))
    first, second = await waiting(2)
    assert (first["id"], second["id"]) == (bush.id, hiker.id)
    assert await page.get(first["picture"]) == (200, "image/jpeg", b"bush-jpeg")
    assert await page.get(second["picture"]) == (200, "image/jpeg", b"hiker-jpeg")
    await page.answer(second, True)
    assert await asyncio.wait_for(asking, 2) == Answer(hiker, True)


async def test_a_target_the_mission_adds_while_it_asks_shows_up(server, page, waiting, hiker, bush):
    requests = [bush]
    asking = asyncio.create_task(server.ask(requests, timeout=0))
    await waiting(1)
    requests.append(hiker)
    _, added = await waiting(2)
    await page.answer(added, True)
    assert await asyncio.wait_for(asking, 2) == Answer(hiker, True)


async def test_the_page_shows_what_the_mission_learns_about_a_target_while_it_asks(server, page, hiker):
    asking = asyncio.create_task(server.ask([hiker], timeout=0))
    [before] = (await page.until(lambda state: state["targets"]))["targets"]
    hiker.position, hiker.hits = Waypoint(37, -96, 0), 4
    [moved] = (await page.until(lambda state: state["targets"][0]["hits"] == 4))["targets"]
    assert moved["position"]["lat"] == 37 and moved["picture"] == before["picture"]
    hiker.crop, hiker.hits = b"clearer-jpeg", 5
    [clearer] = (await page.until(lambda state: state["targets"][0]["hits"] == 5))["targets"]
    assert clearer["picture"] != before["picture"]
    assert await page.get(clearer["picture"]) == (200, "image/jpeg", b"clearer-jpeg")
    asking.cancel()


async def test_only_the_first_answer_counts_until_the_mission_asks_again(server, hiker, bush):
    asking = asyncio.create_task(server.ask([bush, hiker], timeout=0))
    await asyncio.sleep(0)
    server._on_message({"type": "answer", "target": bush.id, "approved": False})
    assert [target["id"] for target in server.screen().state["targets"]] == [hiker.id]
    server._on_message({"type": "answer", "target": bush.id, "approved": True})
    server._on_message({"type": "answer", "target": hiker.id, "approved": True})
    assert await asking == Answer(bush, False)


async def test_the_operator_can_look_at_the_targets_they_rejected_and_take_one_back(server, page, hiker, bush):
    asking = asyncio.create_task(server.ask([bush], timeout=0, rejected=[hiker]))
    state = await page.until(lambda state: state["rejected"])
    [waiting], [rejected] = state["targets"], state["rejected"]
    assert (waiting["id"], rejected["id"]) == (bush.id, hiker.id)
    assert await page.get(rejected["picture"]) == (200, "image/jpeg", b"hiker-jpeg")
    await page.take_back(rejected)
    assert await asyncio.wait_for(asking, 2) == Answer(hiker, None)
    await page.until(lambda state: state["rejected"] == [])


async def test_only_a_rejected_target_can_be_taken_back_and_only_a_waiting_one_answered(server, page, hiker, bush):
    asking = asyncio.create_task(server.ask([bush], timeout=0, rejected=[hiker]))
    state = await page.until(lambda state: state["rejected"])
    [waiting], [rejected] = state["targets"], state["rejected"]
    await page.answer(rejected, True)
    await page.answer(rejected, False)
    await page.take_back(waiting)
    await page.answer(waiting, True)
    assert await asyncio.wait_for(asking, 2) == Answer(bush, True)


async def test_an_answer_about_a_target_the_mission_stopped_asking_about_is_ignored(server, page, waiting, hiker, bush):
    asking = asyncio.create_task(server.ask([bush], timeout=0))
    [old] = await waiting(1)
    asking.cancel()
    await waiting(0)
    asking = asyncio.create_task(server.ask([hiker], timeout=0))
    [new] = await waiting(1)
    await page.answer(old, True)
    await page.answer(new, False)
    assert await asyncio.wait_for(asking, 2) == Answer(hiker, False)


async def test_a_question_nobody_answers_in_time_counts_down_and_closes(server, page, waiting, hiker):
    asking = asyncio.create_task(server.ask([hiker], timeout=0.3))
    state = await page.until(lambda state: state["targets"])
    assert state["seconds_to_answer"] == 1
    assert await asyncio.wait_for(asking, 2) is None
    await waiting(0)


async def test_a_question_without_a_time_limit_has_no_countdown(server, page, hiker):
    asking = asyncio.create_task(server.ask([hiker], timeout=0))
    assert (await page.until(lambda state: state["targets"]))["seconds_to_answer"] is None
    asking.cancel()


async def test_the_page_is_told_how_much_has_come_from_the_camera(page):
    before = await page.until(lambda state: True)
    after = await page.until(lambda state: state["camera"]["frames"] > before["camera"]["frames"])
    assert after["now"] > before["now"]
    assert after["camera"]["bytes"] is None


async def test_video_is_the_cameras_picture_made_small(page):
    status, kind, jpeg = await page.get("/camera.jpg")
    assert (status, kind) == (200, "image/jpeg")
    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (40, 40, 3)
    assert picture[20, 20] == pytest.approx((60, 120, 80), abs=3)


@pytest.mark.parametrize("server", [VideoSettings(width=400)], indirect=True)
async def test_video_of_a_small_picture_keeps_its_size(page):
    _, _, jpeg = await page.get("/camera.jpg")
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (100, 100, 3)


async def seconds_to_get(page, pictures):
    started = time.monotonic()
    for _ in range(pictures):
        await page.get("/camera.jpg")
    return time.monotonic() - started


@pytest.mark.parametrize("server", [VideoSettings(width=40, max_fps=20)], indirect=True)
async def test_every_page_gets_video_no_faster_than_the_limit(new_page):
    for took in await asyncio.gather(seconds_to_get(new_page(), 5), seconds_to_get(new_page(), 5)):
        assert 4 / 20 <= took < 1


async def test_without_a_limit_video_goes_as_fast_as_the_page_asks(page):
    assert await seconds_to_get(page, 20) < 1


async def test_video_never_takes_a_frame_from_the_mission(page, camera, monkeypatch):
    monkeypatch.setattr(camera, "latest", AsyncMock())
    status, _, _ = await page.get("/camera.jpg")
    assert status == 200
    camera.latest.assert_not_called()


async def test_video_fails_instead_of_showing_an_old_picture_once_the_camera_stops(page, camera, monkeypatch):
    monkeypatch.setattr(bv_gcs, "_FRAME_TIMEOUT_S", 0.05)
    await camera.stop()
    status, _, _ = await page.get("/camera.jpg")
    assert status == 503


async def test_losing_a_page_leaves_the_others_working(server, page, new_page, caplog):
    lost = new_page()
    await lost.open()
    with caplog.at_level(logging.WARNING):
        lost.lose_connection()
        server.report("mission_state", "scan")
        await page.until(lambda state: state.get("mission_state") == "scan")
        await asyncio.sleep(0.3)
    assert caplog.records == []


async def test_stopping_closes_every_page(server, page):
    await asyncio.wait_for(server.stop(), 2)
    await page.until_closed()


async def test_the_page_is_served_once_it_is_built(drone, camera, tmp_path):
    (tmp_path / "index.html").write_text("<h1>dashboard</h1>")
    (tmp_path / "logo.png").write_bytes(b"png")
    server = BvGcs(drone, camera, host="127.0.0.1", port=0, web_dist=tmp_path)
    await server.start()
    try:
        async with aiohttp.ClientSession() as client:
            page = Page(client, f"http://127.0.0.1:{server._runner.addresses[0][1]}")
            assert await page.get("/") == (200, "text/html", b"<h1>dashboard</h1>")
            assert await page.get("/logo.png") == (200, "image/png", b"png")
    finally:
        await server.stop()


async def test_null_gcs_never_answers_or_sets_signals(hiker):
    gcs = NullGcs()
    await gcs.start()
    assert await gcs.ask([hiker], timeout=10) is None
    assert gcs.signal("end_laps") is gcs.signal("end_laps")
    assert not gcs.signal("end_laps").is_set()
    await gcs.stop()
