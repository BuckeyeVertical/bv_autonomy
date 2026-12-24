import asyncio
import base64
import logging
import time
from dataclasses import asdict, dataclass, field
from statistics import mean

from bv_autonomy import paths
from bv_autonomy.components.detector import Detector
from bv_autonomy.components.gcs import BvGcs, NullGcs
from bv_autonomy.components.gcs.crop import annotated_crop, off_center
from bv_autonomy.components.localizer import GimbalNadirLocalizer
from bv_autonomy.components.path_planner import SPathPlanner
from bv_autonomy.components.platform import Platform, stop_all
from bv_autonomy.components.recorder import McapRecorder, NullRecorder, RecordedDetector, RecordedGcs, RecordedPayload
from bv_autonomy.components.stitcher import OdmStitcher
from bv_autonomy.geo import distance_m
from bv_autonomy.missions import base
from bv_autonomy.missions.base import Mission, fly_until
from bv_autonomy.missions.confirmation import ConfirmationWindow, Sighting
from bv_autonomy.types import ApprovalRequest, Frame, Intrinsics, StitchProgress, Waypoint, WaypointSequence

log = logging.getLogger(__name__)

FEET = 0.3048

MIN_BATTERY = 0.2

LAP_ALT = 160 * FEET
LAP_SPEED = 10.0
LAP_COUNT = 2
LAP_TOLERANCE = 25.0

SCAN_ALT = 200 * FEET
SCAN_OVERLAP = 0.5
MAP_PHOTO_OVERLAP = 0.8
SCAN_SPEED = 15.0
SCAN_TOLERANCE = 1.0
TRANSIT_SPEED = 10.0

DELIVER_ALT = 160 * FEET
DELIVER_TOLERANCE = 1.0
PAYLOAD_SLOT = "bottle"

HIKER = "person"

CONFIRM_HITS = 3
CONFIRM_FRAMES = 5
CONFIRM_RADIUS_M = 11.0


@dataclass(frozen=True)
class Site:
    """Where the mission flies: each version of the lap the judge can pick, by name, and the search area's corners."""

    laps: dict[str, WaypointSequence]
    scan_area: WaypointSequence


@dataclass
class MissionState(base.MissionState):
    """State of the mission at any time.

    Only whole laps are counted, so a resumed mission starts the lap it was on again. The rules require
    that after the safety pilot takes over.

    A confirmed target waits in unanswered until the operator answers, or until the scan ends with the GCS
    off. Rejecting it moves it to rejected, and taking that back moves it to unanswered again. Every new
    sighting is averaged into its position in either. Deploying to it makes it the target, which becomes
    delivered after the drop.
    """

    path = paths.SUAS2027_STATE

    lap: WaypointSequence
    laps_left: int
    scan_route: WaypointSequence
    unanswered: list[ApprovalRequest] = field(default_factory=list)
    rejected: list[ApprovalRequest] = field(default_factory=list)
    target: Sighting | None = None
    delivered: Sighting | None = None
    stitching: StitchProgress | None = None
    returning: bool = False

    @classmethod
    def new(cls, site: Site, lap: str, intrinsics: Intrinsics) -> "MissionState":
        """Creates the state for a new flight around the named lap, with a scan planned for the given camera."""
        planner = SPathPlanner(intrinsics, SCAN_ALT, SCAN_OVERLAP)
        return cls(lap=site.laps[lap], laps_left=LAP_COUNT, scan_route=planner.plan(site.scan_area))

    @classmethod
    def from_dict(cls, data: dict) -> "MissionState":
        return cls(
            lap=WaypointSequence(Waypoint(**p) for p in data["lap"]),
            laps_left=data["laps_left"],
            scan_route=WaypointSequence(Waypoint(**p) for p in data["scan_route"]),
            unanswered=[_load_request(r) for r in data["unanswered"]],
            rejected=[_load_request(r) for r in data["rejected"]],
            target=_load_sighting(data["target"]) if data["target"] else None,
            delivered=_load_sighting(data["delivered"]) if data["delivered"] else None,
            stitching=_load_stitching(data["stitching"]) if data["stitching"] else None,
            returning=data["returning"],
        )


def _load_sighting(data: dict) -> Sighting:
    return Sighting(data["label"], Waypoint(**data["position"]))


def _load_request(data: dict) -> ApprovalRequest:
    return ApprovalRequest(data["label"], Waypoint(**data["position"]), data["confidence"],
                           base64.b64decode(data["crop"]), data["hits"], data["off_center"], data["id"])


def _load_stitching(data: dict) -> StitchProgress:
    return StitchProgress(data["row"], data["heading"], Waypoint(**data["last"]) if data["last"] else None)


class Suas2027(Mission):
    """SUAS 2027: fly laps, scan the search area for the hiker, deliver to them, then return home.

    The scan never stops for a target. Each one confirmed joins a queue for the operator, and the drone
    keeps scanning until they deploy to one. With the GCS off there's nobody to ask, so it scans the whole
    area first and then delivers to the target it saw most often.
    """

    def __init__(self, state: MissionState, platform: Platform, detector: Detector, use_gcs: bool = True,
                 record: bool = True):
        self.state = state
        self.platform = platform
        self.drone = platform.drone
        self.camera = platform.camera
        about = {"mission": "suas2027", "detector": type(detector).__name__}
        self.recorder = McapRecorder(paths.SUAS2027_OUTPUT / "bags", platform, about) if record else NullRecorder()
        self.payload = RecordedPayload(platform.payload, self.recorder)
        self.detector = RecordedDetector(detector, self.recorder)
        self.localizer = GimbalNadirLocalizer()
        self.stitcher = OdmStitcher(output_dir=paths.SUAS2027_OUTPUT / "stitching", overlap=MAP_PHOTO_OVERLAP)
        self.gcs = RecordedGcs(BvGcs(self.drone, self.camera, platform.video) if use_gcs else NullGcs(), self.recorder)
        self.find_target = self.find_with_operator if use_gcs else self.find_alone
        self.window = ConfirmationWindow([HIKER], CONFIRM_HITS, CONFIRM_FRAMES, CONFIRM_RADIUS_M)

    async def run(self):
        async def fly():
            await self.takeoff(self.state.lap[0].alt)
            await self.laps(LAP_SPEED, LAP_TOLERANCE)
            await self.scan(TRANSIT_SPEED, SCAN_SPEED, SCAN_TOLERANCE)

        if not self.state.returning:
            await self.until_called_home(fly())
        await self.return_home()

    async def until_called_home(self, flight):
        """Runs a flight, stopping it if the operator presses return home."""
        called_home = self.gcs.signal("return_home")
        called_home.clear()
        if await fly_until(flight, called_home.wait()):
            log.info("operator pressed return home")

    async def on_abort(self):
        """Holds the drone where it is so the mission can resume, unless the safety pilot is flying it."""
        self.gcs.report("mission_state", "aborted")
        if self.drone.pilot_in_control():
            log.warning("leaving the drone to the safety pilot")
        elif self.drone.in_air():
            log.warning("holding where it is")
            await self.drone.hold()

    async def connect(self, resuming: bool = False):
        """Connects to the drone, readies the payload, camera, detector and GCS, and checks that it's safe to start."""
        log.info("%s with %d laps of %d points and %d scan points left",
                 "resuming" if resuming else "starting a new mission",
                 self.state.laps_left, len(self.state.lap), len(self.state.scan_route))
        await self.platform.start()
        await self.recorder.start()
        home = self.drone.home()
        log.info("drone home at %.6f, %.6f, battery %.0f%%", home.lat, home.lon, self.drone.battery() * 100)
        await self.stitcher.start()
        if self.state.stitching is not None:
            self.stitcher.resume(self.state.stitching)
        started = time.monotonic()
        await self.detector.start()
        log.info("detector loaded in %.0f s", time.monotonic() - started)
        await self.gcs.start()
        self.gcs.report_progress("lap", WaypointSequence([*self.state.lap, self.state.lap[0]]), 0, LAP_SPEED)
        self.preflight_checks(resuming)
        log.info("preflight checks passed")

    async def disconnect(self):
        """Stops the GCS, the detector, the stitcher and the recorder, then the platform."""
        await stop_all(self.gcs.stop, self.detector.stop, self.stitcher.stop, self.recorder.stop, self.platform.stop)

    def preflight_checks(self, resuming: bool = False):
        """Raises if the drone isn't ready to start the mission."""
        if not resuming:
            if self.drone.in_air():
                raise RuntimeError("drone is already flying; not starting the mission")
            if self.drone.is_armed():
                raise RuntimeError("drone is already armed; disarm before starting")
        if self.drone.battery() < MIN_BATTERY:
            raise RuntimeError(f"battery at {self.drone.battery():.0%}; need at least {MIN_BATTERY:.0%}")

    async def takeoff(self, alt: float):
        """Arms and takes off to the given altitude."""
        if self.drone.in_air():
            return
        self.gcs.report("mission_state", "takeoff")
        log.info("taking off to %.1f m", alt)
        await self.drone.arm()
        self.gcs.report("took_off", time.monotonic())
        await self.drone.takeoff(alt)

    async def laps(self, speed: float, tolerance: float):
        """Flies the laps left, each from its first point back to it, stopping early if the operator ends laps."""
        lap, laps_left = self.state.lap, self.state.laps_left
        if not laps_left:
            return
        route = WaypointSequence(lap * laps_left + [lap[0]])
        self.gcs.report("mission_state", "lap")
        log.info("flying %d laps", laps_left)
        end_laps = self.gcs.signal("end_laps")
        end_laps.clear()

        def record_progress(reached: int):
            if reached:
                log.debug("lap point %d of %d", reached, len(route))
            self.gcs.report_progress("lap", route, reached, speed)
            left = laps_left - max(reached - 1, 0) // len(lap)
            self.gcs.report("laps", {"done": LAP_COUNT - left, "total": LAP_COUNT})
            if left != self.state.laps_left:
                log.info("lap done, %d left", left)
                self.state.laps_left = left
                self.state.save()

        flight = self.drone.fly_mission(route, speed, tolerance, on_progress=record_progress)
        if await fly_until(flight, end_laps.wait()):
            log.info("operator ended laps with %d left", self.state.laps_left)
            self.state.laps_left = 0
            self.state.save()
            await self.drone.hold()
        else:
            log.info("laps done")

    async def scan(self, transit_speed: float, speed: float, tolerance: float):
        """Scans the search area for a target, delivers to it, then finishes what's left of the scan for the map."""
        if self.state.target is None and self.state.delivered is None:
            await self.find_target(transit_speed, speed, tolerance)
        if self.state.target is not None:
            await self.deliver(self.state.target, transit_speed)
        self.gcs.report("delivered", self.state.delivered is not None)
        await self.fly_rows(transit_speed, speed, tolerance)

    async def find_with_operator(self, transit_speed: float, speed: float, tolerance: float):
        """Scans until the operator deploys to a target, holding after the scan until they do.

        That includes when they've rejected every one, since they can still take one back. It only goes home by
        itself if the scan confirmed nothing.
        """
        async def search():
            await self.fly_rows(transit_speed, speed, tolerance)
            if self.state.unanswered or self.state.rejected:
                await self.hold_for_operator()

        await fly_until(search(), self.ask_operator())

    async def find_alone(self, transit_speed: float, speed: float, tolerance: float):
        """Scans the whole area, then deploys to the target seen most often, if any were confirmed."""
        await self.fly_rows(transit_speed, speed, tolerance)
        if not self.state.unanswered:
            log.warning("the scan confirmed no targets, so there's nowhere to deliver")
            return
        log.info("picking the target seen most often out of %d", len(self.state.unanswered))
        self.deploy_to(max(self.state.unanswered, key=lambda request: request.hits))

    async def fly_rows(self, transit_speed: float, speed: float, tolerance: float):
        """Flies the scan rows left while watching the camera, without stopping for anything it sees.

        If it's cut short, the rows left start from where the drone was.
        """
        route = self.state.scan_route
        if not route:
            return
        self.gcs.report("mission_state", "scan")
        self.gcs.report_progress("scan", route, 0, speed)
        log.info("scanning, %d points left", len(route))
        await self.drone.goto(route[0], transit_speed, tolerance)

        def record_progress(reached: int):
            if reached:
                log.debug("scan point %d of %d", reached, len(route))
            self.gcs.report_progress("scan", route, reached, speed)
            self.state.scan_route = WaypointSequence(route[max(reached - 1, 0):] if reached < len(route) else [])
            self.state.save()

        flight = self.drone.fly_mission(route, speed, tolerance, on_progress=record_progress)
        try:
            await fly_until(flight, self.watch())
        except asyncio.CancelledError:
            self.continue_scan_from_here()
            raise
        finally:
            self.gcs.report("confirm_window", None)
        log.info("scan done")

    def continue_scan_from_here(self):
        """Makes the scan segment being flown start where the drone is, so the scan carries on from here."""
        if self.state.scan_route:
            here = self.drone.position()
            self.state.scan_route = WaypointSequence([Waypoint(here.lat, here.lon, SCAN_ALT),
                                                      *self.state.scan_route[1:]])
            self.state.save()

    async def watch(self):
        """Adds each camera frame to the map, and looks for the hiker in it until the operator has deployed."""
        self.window.clear()
        camera_lost = False
        while True:
            frame = await self.camera.latest(timeout=1.0)
            if (frame is None) != camera_lost:
                camera_lost = frame is None
                log.warning("camera frames stopped" if camera_lost else "camera frames are back")
            if frame is None:
                continue
            self.stitcher.add(frame)
            if self.stitcher.progress() != self.state.stitching:
                self.state.stitching = self.stitcher.progress()
                self.state.save()
            if self.state.target is None and self.state.delivered is None:
                await self.look_for_hiker(frame)

    async def look_for_hiker(self, frame: Frame):
        """Looks for the hiker in a frame, and queues a question for the operator about each new target confirmed.

        Seeing a target they've already been asked about improves its position and picture instead.
        """
        seen = []
        for detection in await self.detector.detect(frame):
            if detection.label != HIKER:
                continue
            sighting = Sighting(detection.label, self.localizer.locate(detection), detection)
            asked = self.asked_near(sighting.position)
            if asked is None:
                seen.append(sighting)
            else:
                self.refine(asked, sighting)
        confirmed = self.window.add(seen)
        self.gcs.report("confirm_window", self.window.summary())
        if seen:
            log.debug("window %s", self.window.describe())
        for target, sightings in confirmed:
            self.queue_question(target, sightings)
            self.window.forget(target)

    def asked_near(self, position: Waypoint) -> ApprovalRequest | None:
        """Returns the target at a position if the operator has been asked about it, or None if it's a new one."""
        near = [asked for asked in self.state.unanswered + self.state.rejected
                if distance_m(asked.position, position) <= CONFIRM_RADIUS_M]
        return min(near, key=lambda asked: distance_m(asked.position, position), default=None)

    def refine(self, request: ApprovalRequest, sighting: Sighting):
        """Averages one more sighting into a target the operator has been asked about, and shows them this one if the
        target is closer to the middle of the frame than in the picture they have.
        """
        request.hits += 1
        old, new, detection = request.position, sighting.position, sighting.detection
        request.position = Waypoint(old.lat + (new.lat - old.lat) / request.hits,
                                    old.lon + (new.lon - old.lon) / request.hits, old.alt)
        request.confidence += (detection.confidence - request.confidence) / request.hits
        if off_center(detection) < request.off_center:
            request.crop, request.off_center = annotated_crop(detection), off_center(detection)
        self.state.save()

    def queue_question(self, target: Sighting, sightings: list[Sighting]):
        """Adds a confirmed target to the operator's queue, pictured by the sighting closest to the middle of its
        frame.
        """
        detections = [sighting.detection for sighting in sightings]
        clearest = min(detections, key=off_center)
        request = ApprovalRequest(target.label, target.position, mean(d.confidence for d in detections),
                                  annotated_crop(clearest), len(detections), off_center(clearest))
        self.state.unanswered.append(request)
        self.state.save()
        log.info("confirmed a %s at %.6f, %.6f, %d waiting", target.label, target.position.lat,
                 target.position.lon, len(self.state.unanswered))

    async def ask_operator(self):
        """Asks the operator about the targets in the queue, in any order, and returns once they deploy to one.

        One they rejected goes back in the queue if they take that back.
        """
        while True:
            request, approved = await self.gcs.ask(self.state.unanswered, timeout=0, rejected=self.state.rejected)
            if approved:
                self.deploy_to(request)
                return
            if approved is None:
                did, moved_from, moved_to = "took back rejecting", self.state.rejected, self.state.unanswered
            else:
                did, moved_from, moved_to = "rejected", self.state.unanswered, self.state.rejected
            log.info("operator %s the %s at %.6f, %.6f", did, request.label, request.position.lat,
                     request.position.lon)
            moved_from.remove(request)
            moved_to.append(request)
            self.state.save()

    def deploy_to(self, request: ApprovalRequest):
        """Makes a confirmed target the one to deliver to, dropping the rest since there's only one payload."""
        log.info("deploying to the %s at %.6f, %.6f, averaged over %d sightings", request.label,
                 request.position.lat, request.position.lon, request.hits)
        self.state.target = Sighting(request.label, request.position)
        self.state.unanswered.clear()
        self.state.save()

    async def hold_for_operator(self):
        """Holds until it's cancelled, by the operator deploying to a target or calling the drone home."""
        self.gcs.report("mission_state", "wait")
        log.info("holding for the operator, with %d targets waiting and %d rejected", len(self.state.unanswered),
                 len(self.state.rejected))
        await self.drone.hold()
        await asyncio.Event().wait()

    async def deliver(self, target: Sighting, speed: float):
        """Flies over the target and drops the payload."""
        self.gcs.report("mission_state", "deliver")
        self.gcs.report("drop_point", asdict(target.position))
        log.info("flying to the %s to drop the %s", target.label, PAYLOAD_SLOT)
        above = Waypoint(target.position.lat, target.position.lon, DELIVER_ALT)
        await self.drone.goto(above, speed, DELIVER_TOLERANCE)
        await self.drone.hold()
        log.info("over the %s, %.1f m off, dropping the %s", target.label,
                 distance_m(self.drone.position(), target.position), PAYLOAD_SLOT)
        await self.payload.release(PAYLOAD_SLOT)
        log.info("delivered the %s to the %s", PAYLOAD_SLOT, target.label)
        self.state.target, self.state.delivered = None, target
        self.state.save()

    async def return_home(self):
        """Flies back to the home position and lands there, building the map from the scan on the way."""
        self.state.returning = True
        self.state.save()
        self.gcs.report("mission_state", "return")
        log.info("returning home and building the map")
        await self.detector.stop()
        await self.camera.stop()
        stitching = asyncio.create_task(self.build_map())
        try:
            await self.drone.return_home()
        except BaseException:
            stitching.cancel()
            raise
        self.gcs.report("mission_state", "landed")
        log.info("landed")
        await stitching

    async def build_map(self):
        """Builds the map from the scan's frames, logging a failure instead of raising it."""
        started = time.monotonic()
        try:
            path = await self.stitcher.stitch()
            self.gcs.report("map", str(path))
            log.info("map saved to %s, stitched in %.0f s", path, time.monotonic() - started)
        except Exception:
            log.exception("could not build the map")
