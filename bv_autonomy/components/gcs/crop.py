"""The picture of one target, for the operator to judge it by."""

import cv2
import numpy as np

from bv_autonomy.types import Detection

_WIDTH_TO_HEIGHT = 3 / 2
_BOX_BGR = (31, 209, 255)
_BOX_GAP_PX = 5


def off_center(detection: Detection) -> float:
    """Returns how far a detection is from the middle of its frame, from 0 there to 1 at the edge.

    The closer it is, the better its picture: there's ground all around it, and it's seen from straight above.
    """
    height, width = detection.frame.image.shape[:2]
    x1, y1, x2, y2 = detection.box
    return max(abs((x1 + x2) / width - 1), abs((y1 + y2) / height - 1))


def annotated_crop(detection: Detection, margin: float = 2.5, min_height: int = 240, max_height: int = 680,
                   quality: int = 85) -> bytes:
    """Returns a JPEG of a detection and the ground around it, sized so the operator can see it clearly.

    Every picture has the same shape, with the detection in the middle and a box around it. Anything past the
    edge of the frame is black.
    """
    x1, y1, x2, y2 = detection.box
    around = max((y2 - y1) * margin, (x2 - x1) * margin / _WIDTH_TO_HEIGHT, min_height)
    scale = min(1.0, max_height / around)
    width, height = round(around * scale * _WIDTH_TO_HEIGHT), round(around * scale)

    shift_x, shift_y = round(width / 2 - scale * (x1 + x2) / 2), round(height / 2 - scale * (y1 + y2) / 2)
    crop = cv2.warpAffine(detection.frame.image, np.float32([[scale, 0, shift_x], [0, scale, shift_y]]),
                          (width, height))
    cv2.rectangle(crop, (round(x1 * scale + shift_x) - _BOX_GAP_PX, round(y1 * scale + shift_y) - _BOX_GAP_PX),
                  (round(x2 * scale + shift_x) + _BOX_GAP_PX, round(y2 * scale + shift_y) + _BOX_GAP_PX), _BOX_BGR, 2)

    _, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpeg.tobytes()
