"""EXIF geotags for stitch frames, ported from bv_core's frame_metadata.py.

ODM reconstructs far better from frames that carry their own position, time and camera model.
"""

from dataclasses import dataclass
from datetime import datetime

import piexif

MM_PER_INCH = 25.4

_FOCAL_SCALE = 1000000
_RESOLUTION_SCALE = 10000
_METRE_SCALE = 1000
_DEGREE_SCALE = 1000
_ARCSECOND_SCALE = 10000


@dataclass(frozen=True)
class CameraExif:
    """Static EXIF describing one calibrated camera."""

    make: str
    model: str
    focal_length_mm: float
    sensor_width_mm: float
    sensor_height_mm: float

    @classmethod
    def from_calibration(cls, make: str, model: str, fx: float, fy: float,
                         calib_width_px: int, calib_height_px: int, sensor_width_mm: float):
        """Works out the physical camera that matches a calibration."""
        focal_length_mm = fx * sensor_width_mm / calib_width_px
        sensor_height_mm = focal_length_mm * calib_height_px / fy
        return cls(make, model, focal_length_mm, sensor_width_mm, sensor_height_mm)

    def exif_dict(self, image_width_px: int, image_height_px: int) -> dict:
        """Returns the camera's EXIF tags for an image of the given size."""
        x_res = image_width_px * MM_PER_INCH / self.sensor_width_mm
        y_res = image_height_px * MM_PER_INCH / self.sensor_height_mm
        return {
            "0th": {
                piexif.ImageIFD.Make: self.make.encode("ascii", "replace"),
                piexif.ImageIFD.Model: self.model.encode("ascii", "replace"),
            },
            "Exif": {
                piexif.ExifIFD.FocalLength: _rational(self.focal_length_mm, _FOCAL_SCALE),
                piexif.ExifIFD.FocalPlaneXResolution: _rational(x_res, _RESOLUTION_SCALE),
                piexif.ExifIFD.FocalPlaneYResolution: _rational(y_res, _RESOLUTION_SCALE),
                piexif.ExifIFD.FocalPlaneResolutionUnit: 2,
            },
        }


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


def build_exif_bytes(camera: CameraExif, geotag: FrameGeotag, image_width_px: int, image_height_px: int) -> bytes:
    """Combines a camera's and a frame's metadata into one EXIF block."""
    cam = camera.exif_dict(image_width_px, image_height_px)
    frame = geotag.exif_dict()
    return piexif.dump({"0th": cam["0th"], "Exif": {**cam["Exif"], **frame["Exif"]}, "GPS": frame["GPS"]})


def _rational(value: float, scale: int) -> tuple[int, int]:
    return round(value * scale), scale


def _dms_rationals(decimal_degrees: float) -> list[tuple[int, int]]:
    """Converts decimal degrees into the degrees, minutes and seconds that EXIF stores."""
    minutes, seconds = divmod(round(abs(decimal_degrees) * 3600 * _ARCSECOND_SCALE), 60 * _ARCSECOND_SCALE)
    degrees, minutes = divmod(minutes, 60)
    return [(degrees, 1), (minutes, 1), (seconds, _ARCSECOND_SCALE)]
