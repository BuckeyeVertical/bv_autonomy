"""Recorder that writes MCAP files, the format of ROS 2 bags, which open in Foxglove.

    telemetry, location        the drone's readings, and its position for Foxglove's map
    camera, camera/frame       the video, and the pose and lens of each frame
    detections, camera/boxes   what the detector found in each frame it checked, and boxes to draw over the video
    report/...                 everything the mission reported
    operator/answer            each answer from the operator about a target
    dashboard, .../pictures    everything their page showed, including the targets they were asked about
    payload/...                each release
    log                        the mission's log
    sim_state                  the simulator's own positions, exactly as sent
"""

import asyncio
import contextlib
import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Coroutine
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
from mcap.writer import Writer

from bv_autonomy import paths
from bv_autonomy.components.platform import Platform
from bv_autonomy.components.recorder import foxglove
from bv_autonomy.components.recorder.base import Recorder
from bv_autonomy.types import Detection, Frame, Picture

log = logging.getLogger(__name__)

_TELEMETRY_PERIOD_S = 0.1
_PICTURE_PERIOD_S = 0.2
_JPEG_QUALITY = 80
_CHUNK_BYTES = 8192
_SYNC_PERIOD_S = 1.0
_MAX_WAITING_BYTES = 250_000_000
_MIN_FREE_BYTES = 2_000_000_000
_RECONNECT_DELAY_S = 0.5
_STOP_TIMEOUT_S = 10.0


@dataclass
class _Message:
    """Something to write: JSON, or a picture, which the thread that writes it turns into JSON."""

    topic: str
    time: float
    content: bytes | Picture | Frame
    schema: str | None = None
    name: str = "camera"


class McapRecorder(Recorder):
    """Writes each run of a mission to its own numbered file.

    Everything goes into a queue, and a thread writes it to disk, so the flight never waits. Pictures are left
    out while too many are waiting or the disk is nearly full, and everything else always fits. If writing fails,
    the recording ends and the flight carries on.

    The file is written in small pieces and pushed to the disk every second, so one that's cut off by a crash is
    only missing its end.

    Video the drone sends is kept exactly as it arrives. Any other camera's pictures are compressed here, so only
    a few a second are kept, plus every frame the detector checks.
    """

    def __init__(self, directory: Path, platform: Platform, about: dict[str, str]):
        """Sets up a recording of a flight on the platform, described by the names in `about`."""
        self._directory = Path(directory)
        self._drone = platform.drone
        self._camera = platform.camera
        self._sim_state = platform.sim_state
        self._about = {**about, "platform": type(platform).__name__, "camera": type(platform.camera).__name__}
        self._log_handler = _LogHandler(self)
        self._tasks: list[asyncio.Task] = []
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[_Message | None] = queue.Queue()
        self._lock = threading.Lock()
        self._waiting_bytes = 0
        self._recording = False
        self._disk_has_room = True
        self._left_out = 0
        self._keeps_video = False
        self._clock_offset = 0.0

    async def start(self) -> None:
        path = self._directory / f"flight_{len(list(self._directory.glob('flight_*.mcap'))) + 1}.mcap"
        self._clock_offset = time.time() - time.monotonic()
        self._recording = True
        self._thread = threading.Thread(target=self._write_file, args=(path,), name="recorder", daemon=True)
        self._thread.start()
        logging.getLogger("bv_autonomy").addHandler(self._log_handler)
        self._keeps_video = self._camera.tap(self._put_video)
        self.follow(self._record_drone())
        self.follow(self._record_camera())
        if self._sim_state is not None:
            self.follow(self._record_sim_state(*self._sim_state))
        log.info("recording to %s", path)

    async def stop(self) -> None:
        if self._thread is None:
            return
        for task in self._tasks:
            task.cancel()
        await asyncio.wait(self._tasks)
        if self._left_out:
            log.warning("left %d pictures out of the recording", self._left_out)
        logging.getLogger("bv_autonomy").removeHandler(self._log_handler)
        self._recording = False
        self._queue.put(None)
        await asyncio.to_thread(self._thread.join, _STOP_TIMEOUT_S)
        self._thread = None

    def record(self, topic: str, value) -> None:
        self._put(_Message(topic, time.monotonic(), json.dumps(value, default=str).encode()))

    def record_jpeg(self, topic: str, name: str, jpeg: bytes) -> None:
        now = time.monotonic()
        self._put_picture(_Message(topic, now, Picture(jpeg, "jpeg", now), name=name))

    def record_detections(self, frame: Frame, detections: list[Detection]) -> None:
        if not self._keeps_video:
            self._put_frame(frame)
        found = [{"label": d.label, "confidence": float(d.confidence), "box": [float(edge) for edge in d.box]}
                 for d in detections]
        self._put(_Message("detections", frame.time,
                           json.dumps({"sequence": frame.sequence, "found": found}).encode()))
        self._put_drawing("camera/boxes", frame.time, "foxglove.ImageAnnotations",
                          foxglove.boxes(self._wall_ns(frame.time), detections))

    def follow(self, source: Coroutine) -> None:
        self._tasks.append(asyncio.create_task(self._keep_following(source)))

    async def _keep_following(self, source: Coroutine) -> None:
        try:
            await source
        except Exception:
            log.exception("%s failed, so the rest of the recording is without it", source.__qualname__)

    def record_log(self, record: logging.LogRecord) -> None:
        """Keeps a line of the log."""
        now = time.monotonic()
        self._put_drawing("log", now, "foxglove.Log", foxglove.log_line(self._wall_ns(now), record))

    async def _record_drone(self) -> None:
        while True:
            pose, now = self._drone.pose(), time.monotonic()
            self.record("telemetry", {
                "pose": asdict(pose),
                "speed": self._drone.speed(),
                "battery": self._drone.battery(),
                "armed": self._drone.is_armed(),
                "in_air": self._drone.in_air(),
                "pilot_in_control": self._drone.pilot_in_control(),
                "home": asdict(self._drone.home()),
            })
            self._put_drawing("location", now, "foxglove.LocationFix",
                              foxglove.location(self._wall_ns(now), pose.position))
            await asyncio.sleep(_TELEMETRY_PERIOD_S)

    async def _record_camera(self) -> None:
        while True:
            self._put_frame(await self._camera.next())
            if not self._keeps_video:
                await asyncio.sleep(_PICTURE_PERIOD_S)

    async def _record_sim_state(self, host: str, port: int) -> None:
        while True:
            with contextlib.suppress(OSError):
                reader, writer = await asyncio.open_connection(host, port)
                try:
                    while line := await reader.readline():
                        self._put(_Message("sim_state", time.monotonic(), line))
                finally:
                    writer.close()
            await asyncio.sleep(_RECONNECT_DELAY_S)

    def _put_frame(self, frame: Frame) -> None:
        """Queues what's known about a frame, and its picture too unless the video has it."""
        lens = {**asdict(frame.intrinsics), "dist": frame.intrinsics.dist.tolist()}
        about = {"sequence": frame.sequence, "pose": asdict(frame.pose), "intrinsics": lens}
        self._put(_Message("camera/frame", frame.time, json.dumps(about).encode()))
        if not self._keeps_video:
            self._put_picture(_Message("camera", frame.time, frame))

    def _put_video(self, picture: Picture) -> None:
        self._put_picture(_Message("camera", picture.time, picture))

    def _put_drawing(self, topic: str, at: float, schema: str, message: dict) -> None:
        self._put(_Message(topic, at, json.dumps(message).encode(), schema))

    def _put_picture(self, message: _Message) -> None:
        """Queues a picture if there's room for it."""
        if not self._recording:
            return
        with self._lock:
            if self._disk_has_room and self._waiting_bytes < _MAX_WAITING_BYTES:
                self._waiting_bytes += _size(message.content)
                self._put(message)
                return
            self._left_out += 1
            first = self._left_out == 1
        if first:
            log.warning("leaving pictures out of the recording because the disk is too slow or nearly full")

    def _put(self, message: _Message) -> None:
        if self._recording:
            self._queue.put(message)

    def _wall_ns(self, at: float) -> int:
        """Returns a monotonic time as nanoseconds since 1970, which is what the file and Foxglove use."""
        return int((at + self._clock_offset) * 1e9)

    def _write_file(self, path: Path) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "xb") as file:
                writer = Writer(file, chunk_size=_CHUNK_BYTES)
                writer.start(library="bv_autonomy")
                writer.add_metadata("flight", {**self._about, "commit": _commit(),
                                               "started": datetime.now().isoformat(timespec="seconds"),
                                               "clock_offset": repr(self._clock_offset)})
                self._write_messages(writer, file)
                writer.finish()
        except Exception:
            self._recording = False
            self._queue.queue.clear()
            log.exception("stopped recording, the flight carries on without it")

    def _write_messages(self, writer: Writer, file) -> None:
        """Writes messages as they come until there are no more."""
        channels = {}
        sync_due = 0.0
        for message in iter(self._queue.get, None):
            data, schema = self._encode(message)
            if message.topic not in channels:
                channels[message.topic] = _add_channel(writer, message.topic, schema)
            at = self._wall_ns(message.time)
            writer.add_message(channels[message.topic], log_time=at, publish_time=at, data=data)
            if time.monotonic() >= sync_due:
                file.flush()
                os.fsync(file.fileno())
                self._disk_has_room = shutil.disk_usage(self._directory).free > _MIN_FREE_BYTES
                sync_due = time.monotonic() + _SYNC_PERIOD_S

    def _encode(self, message: _Message) -> tuple[bytes, str | None]:
        """Returns a message as JSON, and the name of its schema."""
        content = message.content
        if isinstance(content, bytes):
            return content, message.schema
        with self._lock:
            self._waiting_bytes -= _size(content)
        picture = _compress(content) if isinstance(content, Frame) else content
        drawn = foxglove.picture(self._wall_ns(message.time), picture.data, picture.encoding, message.name)
        schema = "foxglove.CompressedImage" if picture.encoding == "jpeg" else "foxglove.CompressedVideo"
        return json.dumps(drawn).encode(), schema


class _LogHandler(logging.Handler):
    """Passes the log on to a recorder."""

    def __init__(self, recorder: McapRecorder):
        super().__init__()
        self._recorder = recorder

    def emit(self, record: logging.LogRecord) -> None:
        self._recorder.record_log(record)


def _add_channel(writer: Writer, topic: str, schema: str | None) -> int:
    """Adds a topic of JSON messages to the file. The ones Foxglove draws have a schema, and the rest don't."""
    schema_id = 0
    if schema is not None:
        schema_id = writer.register_schema(schema, "jsonschema", json.dumps(foxglove.SCHEMAS[schema]).encode())
    return writer.register_channel(topic, "json", schema_id)


def _size(content: Picture | Frame) -> int:
    return content.image.nbytes if isinstance(content, Frame) else len(content.data)


def _compress(frame: Frame) -> Picture:
    _, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    return Picture(jpeg.tobytes(), "jpeg", frame.time)


def _commit() -> str:
    """Returns the commit this code is from, marked dirty if it's been changed since."""
    found = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=paths.REPO_DIR,
                           capture_output=True, text=True)
    return found.stdout.strip()
