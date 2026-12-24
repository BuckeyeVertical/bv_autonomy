import argparse
import asyncio

from bv_autonomy import paths
from bv_autonomy.components.platform import X650Platform
from bv_autonomy.missions.base import confirm, start_logging
from bv_autonomy.missions.suas2026 import MissionState, Suas2026, sites


async def main(resume: bool, record: bool):
    """Flies the mission, or carries on with the last run's if resuming.

    It's recorded if asked to, or on a platform that always is.
    """
    if not resume:
        paths.archive_outputs(paths.SUAS2026_OUTPUT)
    start_logging(paths.SUAS2026_OUTPUT / "logs")
    platform = X650Platform()
    site = sites.GLACIER
    state = MissionState.load() if resume else MissionState.new(site, platform.intrinsics)
    state.save()
    mission = Suas2026(site, state, platform, record or platform.always_record)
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
    parser.add_argument("--record", action="store_true", help="record a simulator run; an aircraft's always are")
    args = parser.parse_args()
    asyncio.run(main(args.resume, args.record))
