"""Messages in the shapes Foxglove draws: positions on a map, pictures, boxes over them, and log lines.

https://docs.foxglove.dev/docs/visualization/message-schemas/introduction
"""

import base64
import logging

from bv_autonomy.types import Detection, Waypoint

_YELLOW = {"r": 1.0, "g": 0.8, "b": 0.1, "a": 1.0}
_CLEAR = {"r": 0.0, "g": 0.0, "b": 0.0, "a": 0.0}
_LINE_LOOP = 2
_BOX_THICKNESS = 4
_LABEL_SIZE = 32


def _object(**properties) -> dict:
    return {"type": "object", "properties": properties}


def _list(items: dict) -> dict:
    return {"type": "array", "items": items}


_TEXT = {"type": "string"}
_NUMBER = {"type": "number"}
_INTEGER = {"type": "integer"}
_BYTES = {"type": "string", "contentEncoding": "base64"}
_TIME = _object(sec=_INTEGER, nsec=_INTEGER)
_POINT = _object(x=_NUMBER, y=_NUMBER)
_COLOR = _object(r=_NUMBER, g=_NUMBER, b=_NUMBER, a=_NUMBER)
_PICTURE = _object(timestamp=_TIME, frame_id=_TEXT, data=_BYTES, format=_TEXT)

SCHEMAS = {
    "foxglove.CompressedImage": _PICTURE,
    "foxglove.CompressedVideo": _PICTURE,
    "foxglove.LocationFix": _object(
        timestamp=_TIME, frame_id=_TEXT, latitude=_NUMBER, longitude=_NUMBER, altitude=_NUMBER,
        position_covariance=_list(_NUMBER), position_covariance_type=_INTEGER),
    "foxglove.ImageAnnotations": _object(
        circles=_list(_object()),
        points=_list(_object(timestamp=_TIME, type=_INTEGER, points=_list(_POINT), outline_color=_COLOR,
                             outline_colors=_list(_COLOR), fill_color=_COLOR, thickness=_NUMBER)),
        texts=_list(_object(timestamp=_TIME, position=_POINT, text=_TEXT, font_size=_NUMBER, text_color=_COLOR,
                            background_color=_COLOR))),
    "foxglove.Log": _object(
        timestamp=_TIME, level=_INTEGER, message=_TEXT, name=_TEXT, file=_TEXT, line=_INTEGER),
}


def picture(time_ns: int, data: bytes, encoding: str, name: str) -> dict:
    """Returns a CompressedImage, or a CompressedVideo if it's encoded as video."""
    return {"timestamp": _timestamp(time_ns), "frame_id": name, "data": base64.b64encode(data).decode(),
            "format": encoding}


def location(time_ns: int, position: Waypoint) -> dict:
    """Returns a LocationFix."""
    return {"timestamp": _timestamp(time_ns), "frame_id": "drone", "latitude": position.lat,
            "longitude": position.lon, "altitude": position.alt, "position_covariance": [0.0] * 9,
            "position_covariance_type": 0}


def boxes(time_ns: int, detections: list[Detection]) -> dict:
    """Returns ImageAnnotations with a labeled box around each detection."""
    timestamp = _timestamp(time_ns)
    points, texts = [], []
    for detection in detections:
        x1, y1, x2, y2 = (float(edge) for edge in detection.box)
        points.append({
            "timestamp": timestamp, "type": _LINE_LOOP, "thickness": _BOX_THICKNESS,
            "points": [{"x": x1, "y": y1}, {"x": x2, "y": y1}, {"x": x2, "y": y2}, {"x": x1, "y": y2}],
            "outline_color": _YELLOW, "outline_colors": [], "fill_color": _CLEAR,
        })
        texts.append({
            "timestamp": timestamp, "position": {"x": x1, "y": y1}, "font_size": _LABEL_SIZE,
            "text": f"{detection.label} {detection.confidence:.0%}", "text_color": _YELLOW,
            "background_color": _CLEAR,
        })
    return {"circles": [], "points": points, "texts": texts}


def log_line(time_ns: int, record: logging.LogRecord) -> dict:
    """Returns a Log. Its levels count up from debug at 1."""
    return {"timestamp": _timestamp(time_ns), "level": record.levelno // 10,
            "message": logging.Formatter().format(record), "name": record.name, "file": record.filename,
            "line": record.lineno}


def _timestamp(time_ns: int) -> dict:
    return {"sec": time_ns // 10**9, "nsec": time_ns % 10**9}
