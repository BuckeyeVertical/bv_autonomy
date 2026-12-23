import argparse
import asyncio

from bv_autonomy import paths
from bv_autonomy.components.platform import Platform, SimPlatform
from bv_autonomy.missions.base import confirm, start_logging
from bv_autonomy.missions.suas2027 import MissionState, Suas2027, sites

SITE = sites.SIM


async def main(platform: Platform, lap: str | None, resume: bool, use_gcs: bool):
    """Flies the named version of the lap, or carries on with the last run's if resuming."""
    if not resume:
        paths.archive_outputs(paths.SUAS2027_OUTPUT)
    start_logging(paths.SUAS2027_OUTPUT / "logs")
    state = MissionState.load() if resume else MissionState.new(SITE, lap, platform.intrinsics)
    state.save()
    mission = Suas2027(state, platform, use_gcs)
    try:
        await mission.connect(resuming=resume)
        if not await confirm("Preflight checks passed. Start the mission? [y/N] "):
            return
        await mission.start()
    finally:
        await mission.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--lap", choices=SITE.laps, help="the version of the lap the judge picked")
    choice.add_argument("--resume", action="store_true", help="carry on from the start of the lap the last run was on")
    parser.add_argument("--no-gcs", action="store_true",
                        help="fly without the dashboard, delivering to the target seen most often")
    args = parser.parse_args()
    asyncio.run(main(SimPlatform(), args.lap, args.resume, use_gcs=not args.no_gcs))
