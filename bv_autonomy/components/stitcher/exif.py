"""EXIF geotags for stitch frames, ported from bv_core's frame_metadata.py.

ODM reconstructs far better from frames that carry their own position, time and camera model.
"""

from dataclasses import dataclass
from datetime import datetime

import piexif

from bv_autonomy.types import Intrinsics

_MM_PER_INCH = 25.4
_FOCAL_LENGTH_MM = 10

_RESOLUTION_SCALE = 10000
_METRE_SCALE = 1000
_DEGREE_SCALE = 1000
_ARCSECOND_SCALE = 10000


@dataclass(frozen=True)
class FrameGeotag:
    """Where, when and which way the drone was when one frame was taken."""

    latitude: float
    longitude: float
    altitude_m: float
    heading_deg: float
    captured_at: datetime

    def exif_dict(self) -> dict:
        """Returns the frame's EXIF tags."""
        return {
            "Exif": {
                piexif.ExifIFD.DateTimeOriginal: self.captured_at.strftime("%Y:%m:%d %H:%M:%S").encode("ascii"),
                piexif.ExifIFD.SubSecTimeOriginal: f"{self.captured_at.microsecond // 1000:03d}".encode("ascii"),
            },
            "GPS": {
                piexif.GPSIFD.GPSLatitude: _dms_rationals(self.latitude),
                piexif.GPSIFD.GPSLatitudeRef: b"N" if self.latitude >= 0.0 else b"S",
                piexif.GPSIFD.GPSLongitude: _dms_rationals(self.longitude),
                piexif.GPSIFD.GPSLongitudeRef: b"E" if self.longitude >= 0.0 else b"W",
                piexif.GPSIFD.GPSAltitude: _rational(abs(self.altitude_m), _METRE_SCALE),
                piexif.GPSIFD.GPSAltitudeRef: 0 if self.altitude_m >= 0.0 else 1,
                piexif.GPSIFD.GPSImgDirection: _rational(self.heading_deg, _DEGREE_SCALE),
                piexif.GPSIFD.GPSImgDirectionRef: b"T",
            },
        }


def build_exif_bytes(intrinsics: Intrinsics, geotag: FrameGeotag) -> bytes:
    """Combines a frame's lens and geotag into one EXIF block.

    ODM only uses how the focal length compares to the width of the sensor, so the focal length is made up and the
    size of the pixels is worked out to match it.
    """
    per_inch = _MM_PER_INCH / _FOCAL_LENGTH_MM
    lens = {
        piexif.ExifIFD.FocalLength: (_FOCAL_LENGTH_MM, 1),
        piexif.ExifIFD.FocalPlaneXResolution: _rational(intrinsics.fx * per_inch, _RESOLUTION_SCALE),
        piexif.ExifIFD.FocalPlaneYResolution: _rational(intrinsics.fy * per_inch, _RESOLUTION_SCALE),
        piexif.ExifIFD.FocalPlaneResolutionUnit: 2,
    }
    frame = geotag.exif_dict()
    return piexif.dump({"Exif": {**lens, **frame["Exif"]}, "GPS": frame["GPS"]})


def _rational(value: float, scale: int) -> tuple[int, int]:
    return round(value * scale), scale


def _dms_rationals(decimal_degrees: float) -> list[tuple[int, int]]:
    """Converts decimal degrees into the degrees, minutes and seconds that EXIF stores."""
    minutes, seconds = divmod(round(abs(decimal_degrees) * 3600 * _ARCSECOND_SCALE), 60 * _ARCSECOND_SCALE)
    degrees, minutes = divmod(minutes, 60)
    return [(degrees, 1), (minutes, 1), (seconds, _ARCSECOND_SCALE)]
