import cv2
import numpy as np
import pytest

from bv_autonomy.components.gcs.crop import annotated_crop, off_center
from bv_autonomy.types import Detection


def crop_of(frame, box) -> np.ndarray:
    """Returns the picture of a box in a gray 2000 by 1000 frame, whose target is red."""
    frame.image = np.full((1000, 2000, 3), 128, dtype=np.uint8)
    x1, y1, x2, y2 = box
    frame.image[y1:y2, x1:x2] = (0, 0, 255)
    jpeg = annotated_crop(Detection("person", 0.94, box, frame))
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def middle_of(mask: np.ndarray) -> tuple[float, float]:
    """Returns the middle of the pixels that are set, as fractions of the width and height."""
    ys, xs = np.nonzero(mask)
    return (xs.min() + xs.max() + 1) / 2 / mask.shape[1], (ys.min() + ys.max() + 1) / 2 / mask.shape[0]


def red(crop: np.ndarray) -> np.ndarray:
    return (crop[:, :, 2] > 200) & (crop[:, :, 1] < 60)


def yellow(crop: np.ndarray) -> np.ndarray:
    return (crop[:, :, 2] > 200) & (crop[:, :, 1] > 160) & (crop[:, :, 0] < 90)


@pytest.mark.parametrize("box,size", [
    ((995, 495, 1005, 505), (240, 360)),
    ((950, 400, 1050, 600), (500, 750)),
    ((800, 480, 1200, 520), (667, 1000)),
    ((600, 200, 1400, 800), (680, 1020)),
])
def test_shows_the_ground_around_the_target_in_the_same_shape_whatever_its_size(frame, box, size):
    assert crop_of(frame, box).shape[:2] == size


@pytest.mark.parametrize("box", [
    (980, 480, 1020, 520), (600, 200, 1400, 800), (0, 0, 40, 40), (1960, 960, 2000, 1000), (0, 480, 30, 540),
])
def test_target_is_in_the_middle_with_a_box_around_it_wherever_it_was(frame, box):
    crop = crop_of(frame, box)
    assert middle_of(red(crop)) == pytest.approx((0.5, 0.5), abs=0.01)
    assert middle_of(yellow(crop)) == pytest.approx((0.5, 0.5), abs=0.01)
    assert yellow(crop).sum() > 200


def test_past_the_edge_of_the_frame_is_black(frame):
    crop = crop_of(frame, (0, 0, 40, 40))
    assert crop[:60, :100].max() < 10
    assert crop[-20:, -20:].min() > 100


def test_a_small_target_keeps_every_pixel(frame):
    rng = np.random.default_rng(0)
    frame.image = cv2.GaussianBlur(rng.integers(0, 256, (1000, 2000, 3), dtype=np.uint8), (9, 9), 0)
    jpeg = annotated_crop(Detection("person", 0.94, (901, 401, 950, 480), frame), quality=100)
    crop = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).astype(int)
    top, left = 440 - 120, 926 - 180
    inside = crop[90:150, 165:195] - frame.image[top + 90:top + 150, left + 165:left + 195]
    assert np.abs(inside).max() < 12


@pytest.mark.parametrize("box,expected", [
    ((990, 490, 1010, 510), 0),
    ((490, 490, 510, 510), 0.5),
    ((990, 740, 1010, 760), 0.5),
    ((490, 240, 510, 260), 0.5),
    ((1980, 490, 2000, 510), 0.99),
    ((0, 740, 20, 760), 0.99),
])
def test_how_far_off_center_a_target_is_goes_by_the_edge_it_is_closest_to(frame, box, expected):
    frame.image = np.zeros((1000, 2000, 3), dtype=np.uint8)
    assert off_center(Detection("person", 0.9, box, frame)) == pytest.approx(expected)
