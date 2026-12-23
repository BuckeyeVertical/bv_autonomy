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
from bv_autonomy.types import ApprovalRequest, Waypoint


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

    async def answer(self, question, approved):
        await self._ws.send_json({"type": "answer", "question": question["id"], "approved": approved})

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
    max_video_fps = getattr(request, "param", None)
    server = BvGcs(drone, camera, max_video_fps, host="127.0.0.1", port=0, web_dist=tmp_path, video_width=40)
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
def request_approval():
    return ApprovalRequest("person", Waypoint(36, -96, 0), 0.9, b"jpeg-crop", hits=3)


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
    await drone.arm()
    await drone.takeoff(20)
    await page.until(lambda state: state["drone"]["alt"] > 19)


@pytest.mark.parametrize("button", ["end_laps", "return_home", "one_a_later_mission_adds"])
async def test_a_button_looks_pressed_from_when_the_mission_is_told_until_it_makes_it_ready_again(server, page, button):
    assert not server.signal(button).is_set()
    await page.press(button)
    await asyncio.wait_for(server.signal(button).wait(), 2)
    await page.until(lambda state: state["pressed"] == [button])
    server.signal(button).clear()
    await page.until(lambda state: state["pressed"] == [])


@pytest.mark.parametrize("approved", [True, False])
async def test_the_operators_answer_reaches_the_mission_and_closes_the_question(server, page, request_approval, approved):
    asking = asyncio.create_task(server.ask(request_approval, timeout=0))
    question = (await page.until(lambda state: state["question"]))["question"]
    assert question["label"] == "person"
    assert question["position"] == {"lat": 36, "lon": -96, "alt": 0}
    assert question["hits"] == 3
    assert question["seconds_left"] is None
    assert await page.get(f"/crop/{question['id']}.jpg") == (200, "image/jpeg", b"jpeg-crop")

    await page.answer(question, approved)
    assert await asyncio.wait_for(asking, 2) is approved
    await page.until(lambda state: state["question"] is None)
    status, _, _ = await page.get(f"/crop/{question['id']}.jpg")
    assert status == 404


async def test_a_question_shows_what_the_mission_learns_while_it_waits(server, page, request_approval):
    asking = asyncio.create_task(server.ask(request_approval, timeout=0))
    await page.until(lambda state: state["question"])
    request_approval.position, request_approval.hits = Waypoint(37, -96, 0), 4
    question = (await page.until(lambda state: state["question"]["hits"] == 4))["question"]
    assert question["position"]["lat"] == 37
    asking.cancel()


async def test_only_the_first_answer_to_the_question_being_asked_counts(server, page, request_approval):
    first = asyncio.create_task(server.ask(request_approval, timeout=0))
    old = (await page.until(lambda state: state["question"]))["question"]
    await page.answer(old, False)
    await page.answer(old, True)
    assert await asyncio.wait_for(first, 2) is False

    second = asyncio.create_task(server.ask(request_approval, timeout=0))
    new = (await page.until(lambda state: state["question"] and state["question"]["id"] != old["id"]))["question"]
    await page.answer(old, True)
    await page.answer(new, False)
    assert await asyncio.wait_for(second, 2) is False


async def test_an_old_questions_address_never_gives_a_new_ones_picture(server, page, request_approval):
    first = asyncio.create_task(server.ask(request_approval, timeout=0))
    old = (await page.until(lambda state: state["question"]))["question"]
    await page.answer(old, False)
    await asyncio.wait_for(first, 2)
    second = asyncio.create_task(server.ask(request_approval, timeout=0))
    await page.until(lambda state: state["question"] and state["question"]["id"] != old["id"])
    status, _, _ = await page.get(f"/crop/{old['id']}.jpg")
    assert status == 404
    second.cancel()


async def test_a_question_nobody_answers_in_time_counts_down_and_closes(server, page, request_approval):
    asking = asyncio.create_task(server.ask(request_approval, timeout=0.3))
    question = (await page.until(lambda state: state["question"]))["question"]
    assert question["seconds_left"] == 1
    assert await asyncio.wait_for(asking, 2) is None
    await page.until(lambda state: state["question"] is None)


async def test_a_question_closes_when_the_mission_stops_asking(server, page, request_approval):
    asking = asyncio.create_task(server.ask(request_approval, timeout=0))
    await page.until(lambda state: state["question"])
    asking.cancel()
    await page.until(lambda state: state["question"] is None)


async def test_video_is_the_cameras_picture_made_small(page):
    status, kind, jpeg = await page.get("/camera.jpg")
    assert (status, kind) == (200, "image/jpeg")
    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (40, 40, 3)
    assert picture[20, 20] == pytest.approx((60, 120, 80), abs=3)


async def test_video_of_a_small_picture_keeps_its_size(page, server):
    server._video_width = 400
    _, _, jpeg = await page.get("/camera.jpg")
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (100, 100, 3)


async def seconds_to_get(page, pictures):
    started = time.monotonic()
    for _ in range(pictures):
        await page.get("/camera.jpg")
    return time.monotonic() - started


@pytest.mark.parametrize("server", [20], indirect=True)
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


async def test_null_gcs_never_approves_or_sets_signals(request_approval):
    gcs = NullGcs()
    await gcs.start()
    assert await gcs.ask(request_approval, timeout=10) is None
    assert gcs.signal("end_laps") is gcs.signal("end_laps")
    assert not gcs.signal("end_laps").is_set()
    await gcs.stop()
