import argparse
import asyncio

from bv_autonomy import paths
from bv_autonomy.components.platform import X650Platform
from bv_autonomy.missions.base import confirm, start_logging
from bv_autonomy.missions.suas2026 import MissionState, Suas2026, sites


async def main(resume: bool):
    if not resume:
        paths.archive_outputs(paths.SUAS2026_OUTPUT)
    start_logging(paths.SUAS2026_OUTPUT / "logs")
    platform = X650Platform()
    site = sites.GLACIER
    state = MissionState.load() if resume else MissionState.new(site, platform.intrinsics)
    state.save()
    mission = Suas2026(site, state, platform)
    try:
        await mission.connect(resuming=resume)
        if not await confirm("Preflight checks passed. Start the mission? [y/N] "):
            return
        await mission.start()
    finally:
        await mission.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="continue from where the last run left off")
    args = parser.parse_args()
    asyncio.run(main(args.resume))
