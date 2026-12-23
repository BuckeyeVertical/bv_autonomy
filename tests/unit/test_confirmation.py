import pytest

from bv_autonomy.geo import distance_m
from bv_autonomy.missions.confirmation import ConfirmationWindow, Sighting
from bv_autonomy.types import Waypoint

HERE = Waypoint(36.0, -96.0, 0.0)
M = 1 / 111_320


def near(meters_north: float) -> Waypoint:
    return Waypoint(HERE.lat + meters_north * M, HERE.lon, 0.0)


def labels(confirmed: list[tuple[Sighting, list[Sighting]]]) -> list[str]:
    return [target.label for target, _ in confirmed]


@pytest.fixture
def window():
    return ConfirmationWindow({"person": 0, "tent": 1}, hits=2, frames=5, radius_m=11.0)


def test_two_hits_in_window_confirm_at_centroid_even_with_gaps(window):
    assert window.add([Sighting("person", near(0))]) == []
    assert window.add([]) == []
    assert window.add([]) == []
    [(confirmed, _)] = window.add([Sighting("person", near(4))])
    assert confirmed.label == "person"
    assert confirmed.position.lat == pytest.approx(near(2).lat)


def test_sightings_too_far_apart_do_not_confirm(window):
    window.add([Sighting("person", near(0))])
    assert window.add([Sighting("person", near(20))]) == []


def test_a_hit_older_than_the_window_no_longer_counts(window):
    window.add([Sighting("person", near(0))])
    for _ in range(4):
        window.add([])
    assert window.add([Sighting("person", near(0))]) == []
    assert labels(window.add([Sighting("person", near(0))])) == ["person"]


def test_labels_are_confirmed_separately(window):
    window.add([Sighting("person", near(0)), Sighting("tent", near(100))])
    assert labels(window.add([Sighting("tent", near(101))])) == ["tent"]
    window.forget(Sighting("tent", near(101)))
    assert labels(window.add([Sighting("person", near(1))])) == ["person"]


def test_a_target_comes_with_the_sightings_that_confirmed_it_one_from_each_frame(window):
    first, beside, elsewhere, second = [Sighting("person", near(m)) for m in (0, 3, 100, 1)]
    window.add([first, beside, elsewhere, Sighting("tent", near(0))])
    [(_, sightings)] = window.add([second])
    assert len(sightings) == 2 and sightings[0] is first and sightings[1] is second


def test_clear_forgets_earlier_hits(window):
    window.add([Sighting("person", near(0))])
    window.clear()
    assert window.add([Sighting("person", near(0))]) == []
    assert window.summary()["frames"] == 1


def test_summary_matches_dashboard_format(window):
    window.add([Sighting("person", near(0))])
    window.add([])
    assert window.summary({"tent"}) == {
        "required": 2, "window": 5, "frames": 2,
        "classes": [
            {"class_id": 0, "name": "person", "confirmed": False, "hits": [True, False]},
            {"class_id": 1, "name": "tent", "confirmed": True, "hits": [False, False]},
        ],
    }


@pytest.mark.parametrize("hits,frames", [(0, 5), (6, 5)])
def test_impossible_rule_rejected(hits, frames):
    with pytest.raises(ValueError, match="hits"):
        ConfirmationWindow({"person": 0}, hits, frames, 11.0)


def test_describe_shows_which_recent_frames_saw_each_label(window):
    window.add([Sighting("person", near(0))])
    window.add([])
    window.add([Sighting("person", near(1)), Sighting("tent", near(50))])
    status = window.describe()
    assert "person" in status and "tent" in status
    assert status.count("x") == 3


@pytest.fixture
def three_of_five():
    return ConfirmationWindow({"person": 0}, hits=3, frames=5, radius_m=11.0)


def people(*meters_north: float) -> list[Sighting]:
    return [Sighting("person", near(m)) for m in meters_north]


@pytest.mark.parametrize("stray_frame", [0, 1, 2, 3])
def test_a_false_sighting_on_its_own_frame_does_not_hide_a_target(three_of_five, stray_frame):
    frames = [people(0)] * 3
    frames.insert(stray_frame, people(40))
    results = [three_of_five.add(frame) for frame in frames]
    [(confirmed, _)] = next(result for result in results if result)
    assert distance_m(confirmed.position, near(0)) < 0.01


@pytest.mark.parametrize("false_first", [True, False])
def test_a_false_sighting_beside_a_target_does_not_hide_it(three_of_five, false_first):
    for stray in (40, 80):
        assert three_of_five.add(people(stray, 0) if false_first else people(0, stray)) == []
    [(confirmed, _)] = three_of_five.add(people(120, 0) if false_first else people(0, 120))
    assert distance_m(confirmed.position, near(0)) < 0.01


def test_scattered_false_sightings_never_confirm(three_of_five):
    assert not any(three_of_five.add(people(m)) for m in (0, 30, 60, 90, 120, 150))


def test_targets_in_view_together_are_both_confirmed_whatever_their_order(three_of_five):
    three_of_five.add(people(0, 40))
    three_of_five.add(people(40, 0))
    confirmed = three_of_five.add(people(0, 40))
    assert sorted(round(distance_m(target.position, near(0))) for target, _ in confirmed) == [0, 40]


def test_forgetting_a_target_keeps_the_hits_of_another(three_of_five):
    three_of_five.add(people(0))
    three_of_five.add(people(0, 40))
    [(first, _)] = three_of_five.add(people(0, 40))
    three_of_five.forget(first)
    [(second, _)] = three_of_five.add(people(40))
    assert distance_m(second.position, near(40)) < 0.01


def test_labels_not_being_looked_for_are_ignored(three_of_five):
    assert not any(three_of_five.add([Sighting("tent", near(0))]) for _ in range(5))
