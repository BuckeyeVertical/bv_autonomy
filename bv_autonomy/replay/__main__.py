"""Plays back a recorded flight, on the dashboard as the operator saw it and in Bevy.

    uv run python -m bv_autonomy.replay output/suas2027/bags/flight_1.mcap
"""

import argparse
import asyncio
import heapq
import time
from pathlib import Path

from bv_autonomy.components.recorder.bag import Bag, BagMessage
from bv_autonomy.replay.bevy import SIM_STATE, BevyServer, bevy_states
from bv_autonomy.replay.dashboard import DASHBOARD_TOPICS, ReplayedCamera, ReplayedDashboard
from bv_autonomy.types import Waypoint

DASHBOARD_PORT = 8765
BEVY_PORT = 7003


async def replay(bag: Bag, skip: float) -> None:
    """Plays a flight from some seconds in, once the user is ready."""
    first = next(bag.messages(["telemetry"]))
    start = first.time + skip
    home = Waypoint(**first.value()["home"])
    camera = ReplayedCamera()
    dashboard = ReplayedDashboard(bag, camera, DASHBOARD_PORT)
    bevy = BevyServer(BEVY_PORT)
    shown = next(bag.messages(["dashboard"], start), None)
    if shown is not None:
        dashboard.show(shown.value())
        await dashboard.start()
        print(f"Dashboard: http://localhost:{DASHBOARD_PORT}")
    await bevy.start()
    world = f"satellite_map --lat {home.lat:.6f} --lon {home.lon:.6f}"
    if next(bag.messages([SIM_STATE]), None) is not None:
        world = "<the world it was flown in>"
    print(f"Bevy, from bv_bevy: BV_SIM_ENDPOINT=127.0.0.1:{BEVY_PORT} cargo run --release -- {world}")
    await asyncio.to_thread(input, "Open what you want to watch, and once it has loaded, press Enter to play. ")

    async def play(message: BagMessage) -> None:
        if message.topic == SIM_STATE:
            bevy.send(message.data)
        elif message.topic == "dashboard":
            dashboard.show(message.value())
        elif message.topic == "camera/frame":
            camera.describe(message.value())
        else:
            await asyncio.to_thread(camera.show, message.value(), message.time)

    began = time.monotonic()
    try:
        for message in heapq.merge(bag.messages(DASHBOARD_TOPICS, start), bevy_states(bag, home, start),
                                   key=lambda message: message.time):
            await asyncio.sleep(began + message.time - start - time.monotonic())
            await play(message)
        print("The flight is over.")
    finally:
        await dashboard.stop()
        await bevy.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plays back a recorded flight on the dashboard and in Bevy.")
    parser.add_argument("bag", type=Path)
    parser.add_argument("--start", type=float, default=0.0, metavar="SECONDS", help="how far into the flight to start")
    args = parser.parse_args()
    asyncio.run(replay(Bag(args.bag), args.start))
