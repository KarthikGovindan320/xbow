import math

import numpy as np
import pytest

import targeting as tg


def detection(x, y, w=40, h=30, dist=5.0, yaw=0.0):
    return {"bbox": (x, y, w, h), "dist": dist, "yaw": yaw}


def test_distance_follows_the_pinhole_model():
    cam_w = 1280
    fx = (cam_w / 2) / math.tan(math.radians(tg.HFOV_DEG / 2))
    bbox_w = tg.DRONE_REAL_WIDTH_M * fx / 3.0
    assert tg.estimate_distance(bbox_w, cam_w) == pytest.approx(3.0)
    assert tg.estimate_distance(bbox_w / 2, cam_w) == pytest.approx(6.0)


def test_distance_is_zero_for_an_empty_box():
    assert tg.estimate_distance(0, 1280) == 0.0


def test_prediction_extrapolates_constant_velocity():
    kf = tg.make_kalman(100.0, 50.0, vx=40.0, vy=-20.0)
    x, y = tg.predict_future_pos(kf, 0.25)
    assert x == pytest.approx(110.0, abs=1.5)
    assert y == pytest.approx(45.0, abs=1.5)


def test_a_moving_drone_keeps_its_track_id():
    tracker = tg.DroneTracker()
    ids = {tracker.update([detection(100 + 10 * i, 200)], timestamp=i / 30)[0]["id"] for i in range(10)}
    assert ids == {0}


def test_far_apart_drones_get_separate_tracks():
    tracker = tg.DroneTracker()
    out = tracker.update([detection(100, 100), detection(900, 500)], timestamp=0.0)
    assert {t["id"] for t in out} == {0, 1}


def test_stable_frames_count_consecutive_detections():
    tracker = tg.DroneTracker()
    for i in range(4):
        out = tracker.update([detection(300, 300)], timestamp=i / 30)
    assert out[0]["stable_frames"] == 4


def test_lost_track_is_forgotten_after_its_ttl():
    tracker = tg.DroneTracker()
    tracker.update([detection(100, 100)], timestamp=0.0)
    for i in range(tg.TRACK_TTL_FRAMES + 1):
        tracker.update([], timestamp=(i + 1) / 30)
    out = tracker.update([detection(100, 100)], timestamp=1.0)
    assert out[0]["id"] == 1


@pytest.mark.parametrize(
    "dist_step, expected",
    [(-0.2, "AGGRESSIVE"), (-0.05, "APPROACHING"), (0.05, "LEAVING"), (0.0, "HOVERING")],
)
def test_behaviour_follows_radial_velocity(dist_step, expected):
    tracker = tg.DroneTracker()
    for i in range(10):
        out = tracker.update([detection(400, 300, dist=8.0 + dist_step * i)], timestamp=i / 30)
    assert out[0]["behavior"] == expected


def scored(**overrides):
    base = {"dist": 8.0, "radial_vel": 0.0, "lateral_vel": 0.0, "yaw": 0.0, "stable_frames": 5, "behavior": "HOVERING"}
    return {**base, **overrides}


def test_closer_and_approaching_targets_rank_first():
    near_fast = scored(dist=2.0, radial_vel=-5.0, behavior="AGGRESSIVE")
    far_leaving = scored(dist=14.0, radial_vel=1.0, behavior="LEAVING")
    mid = scored(dist=7.0)
    ranked = tg.prioritize_targets([far_leaving, mid, near_fast])
    assert ranked == [near_fast, mid, far_leaving]


def test_threat_scores_stay_within_unit_interval():
    extreme = scored(dist=0.0, radial_vel=-50.0, behavior="AGGRESSIVE")
    calm = scored(dist=100.0, radial_vel=5.0, yaw=180.0, stable_frames=0, behavior="LEAVING")
    for t in tg.prioritize_targets([extreme, calm]):
        assert 0.0 <= t["threat_score"] <= 1.0
    assert extreme["speed_m_s"] == pytest.approx(50.0)


def frame_with_box(fill_bgr_columns, size=(240, 320)):
    frame = np.full((*size, 3), 128, dtype=np.uint8)
    x1, y1, bw, bh = 100, 60, 80, 80
    region = frame[y1 : y1 + bh, x1 : x1 + bw]
    for col in range(bw):
        region[:, col] = fill_bgr_columns(col)
    return frame, (x1, y1, bw, bh)


def test_cyan_yellow_friendly_sticker_is_detected():
    cyan, yellow = (255, 255, 0), (0, 255, 255)
    frame, box = frame_with_box(lambda col: cyan if (col // 4) % 2 == 0 else yellow)
    assert tg.is_sticker_present(frame, *box)


def test_plain_target_has_no_sticker():
    frame, box = frame_with_box(lambda col: (60, 60, 60))
    assert not tg.is_sticker_present(frame, *box)


def test_colours_in_separate_quadrants_are_not_a_sticker():
    cyan, yellow = (255, 255, 0), (0, 255, 255)
    frame, box = frame_with_box(lambda col: cyan if col < 40 else yellow)
    assert not tg.is_sticker_present(frame, *box)


def test_tiny_box_is_never_a_sticker():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert not tg.is_sticker_present(frame, 50, 50, 4, 4)
