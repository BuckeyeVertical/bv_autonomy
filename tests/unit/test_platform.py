import pytest

from bv_autonomy.components.camera import BevyCamera, FakeCamera, LinkCamera, Rx0Camera, SiyiA8Camera
from bv_autonomy.components.camera.bevy_camera import BEVY_INTRINSICS
from bv_autonomy.components.camera.rx0_camera import RX0_INTRINSICS
from bv_autonomy.components.camera.siyi_a8_camera import SIYI_A8_INTRINSICS
from bv_autonomy.components.drone import MavsdkDrone
from bv_autonomy.components.payload import FakePayload, WinchPayload
from bv_autonomy.components.platform import (
    CompDronePlatform, FakePlatform, SimPlatform, X650Platform, sim_platform,
)
from bv_autonomy.components.platform.base import GROUND_ADDRESS, ONBOARD_ADDRESS, ONBOARD_VIDEO
from bv_autonomy.types import VideoSettings

AIRCRAFT = [
    (CompDronePlatform, Rx0Camera, RX0_INTRINSICS, WinchPayload),
    (X650Platform, SiyiA8Camera, SIYI_A8_INTRINSICS, FakePayload),
]


def test_sim_platform_flies_px4_sitl_with_bevys_camera():
    platform = SimPlatform()
    assert isinstance(platform.drone, MavsdkDrone)
    assert platform.drone._address == sim_platform.default_connection()
    assert isinstance(platform.camera, BevyCamera) and platform.camera._drone is platform.drone
    assert platform.intrinsics is BEVY_INTRINSICS
    assert platform.video == VideoSettings()
    assert not platform.always_record


def test_fake_platform_shares_its_drone_with_the_camera(drone):
    platform = FakePlatform(drone)
    assert platform.drone is drone
    assert isinstance(platform.camera, FakeCamera) and platform.camera._drone is drone


def test_the_sim_link_listens_for_px4_on_windows_and_calls_it_on_the_mac(monkeypatch):
    monkeypatch.setattr(sim_platform.sys, "platform", "win32")
    assert sim_platform.default_connection() == "udpin://0.0.0.0:14540"
    monkeypatch.setattr(sim_platform.sys, "platform", "darwin")
    assert sim_platform.default_connection() == "udpout://127.0.0.1:14580"


def test_a_given_sim_address_is_used_as_is():
    assert SimPlatform("udpin://0.0.0.0:14999").drone._address == "udpin://0.0.0.0:14999"


async def test_stopping_a_platform_stops_the_camera_rests_the_payload_and_disconnects_the_drone(drone):
    platform = FakePlatform(drone)
    await platform.camera.start()
    await platform.stop()
    assert platform.camera._task is None
    assert [action for _, action, _ in platform.payload.log] == ["stop"]
    assert drone._task is None


async def test_starting_a_platform_connects_the_drone_before_the_payload_and_camera(drone, monkeypatch):
    platform = FakePlatform(drone)
    order = []
    connect, start_payload, start_camera = drone.connect, platform.payload.start, platform.camera.start

    async def record(name, start):
        order.append(name)
        await start()

    monkeypatch.setattr(drone, "connect", lambda: record("drone", connect))
    monkeypatch.setattr(platform.payload, "start", lambda: record("payload", start_payload))
    monkeypatch.setattr(platform.camera, "start", lambda: record("camera", start_camera))
    await platform.start()
    assert order == ["drone", "payload", "camera"]
    await platform.stop()


async def test_a_failing_camera_stop_still_rests_the_payload_and_disconnects_the_drone(drone, monkeypatch):
    platform = FakePlatform(drone)
    await platform.start()
    error = RuntimeError("camera thread stuck")

    async def broken_stop():
        raise error

    monkeypatch.setattr(platform.camera, "stop", broken_stop)
    with pytest.raises(RuntimeError) as raised:
        await platform.stop()
    assert raised.value is error
    assert [action for _, action, _ in platform.payload.log][-1] == "stop"
    assert drone._task is None


@pytest.mark.parametrize("aircraft,camera,intrinsics,payload", AIRCRAFT)
def test_an_aircraft_flies_on_board_by_default(aircraft, camera, intrinsics, payload):
    platform = aircraft()
    assert platform.drone._address == ONBOARD_ADDRESS
    assert type(platform.camera) is camera and platform.camera._drone is platform.drone
    assert platform.video is ONBOARD_VIDEO
    assert platform.always_record
    assert platform.intrinsics is intrinsics
    assert type(platform.payload) is payload


@pytest.mark.parametrize("aircraft,camera,intrinsics,payload", AIRCRAFT)
def test_offboard_changes_only_the_address_where_frames_come_from_and_the_video(aircraft, camera, intrinsics, payload):
    platform = aircraft(offboard=True)
    assert platform.drone._address == GROUND_ADDRESS
    assert type(platform.camera) is LinkCamera and platform.camera._intrinsics is intrinsics
    assert platform.video == VideoSettings()
    assert platform.always_record
    assert platform.intrinsics is intrinsics
    assert type(platform.payload) is payload


@pytest.mark.parametrize("offboard", [False, True])
@pytest.mark.parametrize("aircraft", [CompDronePlatform, X650Platform])
def test_a_given_aircraft_address_is_used_as_is(aircraft, offboard):
    assert aircraft(offboard, "udpin://0.0.0.0:14999").drone._address == "udpin://0.0.0.0:14999"
