import argparse
import asyncio

from bv_autonomy import paths
from bv_autonomy.components.detector import Detector
from bv_autonomy.components.platform import CompDronePlatform, Platform, SimPlatform, X650Platform
from bv_autonomy.missions.base import confirm, start_logging
from bv_autonomy.missions.suas2027 import MissionState, Suas2027, sites
from bv_autonomy.missions.suas2027.detectors import DETECTORS

SITE = sites.SIM
PLATFORMS = {"sim": SimPlatform, "x650": X650Platform, "comp_drone": CompDronePlatform}


async def main(platform: Platform, detector: Detector, lap: str | None, resume: bool, use_gcs: bool, record: bool):
    """Flies the named version of the lap, or carries on with the last run's if resuming.

    It's recorded if asked to, or on a platform that always is.
    """
    if not resume:
        paths.archive_outputs(paths.SUAS2027_OUTPUT)
    start_logging(paths.SUAS2027_OUTPUT / "logs")
    state = MissionState.load() if resume else MissionState.new(SITE, lap, platform.intrinsics)
    state.save()
    mission = Suas2027(state, platform, detector, use_gcs, record or platform.always_record)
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
    parser.add_argument("--record", action="store_true", help="record a simulator run; an aircraft's always are")
    parser.add_argument("--platform", choices=PLATFORMS, default="sim", help="what to fly, the simulator by default")
    parser.add_argument("--offboard", action="store_true",
                        help="run on a computer on the ground instead of on the aircraft")
    parser.add_argument("--detector", choices=DETECTORS,
                        help="what finds the hiker, by default fake in the simulator and ltdetr on an aircraft")
    args = parser.parse_args()
    if args.offboard and args.platform == "sim":
        parser.error("--offboard needs --platform x650 or comp_drone")
    if args.detector == "fake" and args.platform != "sim":
        parser.error("--detector fake gets the hiker's position from the simulator, so it needs --platform sim")
    platform = PLATFORMS[args.platform](offboard=True) if args.offboard else PLATFORMS[args.platform]()
    detector = DETECTORS[args.detector or ("fake" if args.platform == "sim" else "ltdetr")]()
    asyncio.run(main(platform, detector, args.lap, args.resume, use_gcs=not args.no_gcs, record=args.record))
