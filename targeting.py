"""Target tracking and threat scoring, independent of the camera, models and hardware.

Everything here is pure computation on detections (bounding boxes, distances, timestamps),
so it can be unit-tested without a camera, YOLO weights or the ESP32.
"""

import math
from collections import deque

import cv2
import numpy as np
from filterpy.kalman import KalmanFilter

DRONE_REAL_WIDTH_M      = 0.30
HFOV_DEG                = 70.0
STABLE_FRAMES           = 2    
TRACK_MAX_DIST_PX       = 120
TRACK_HISTORY_LEN       = 60
TRACK_TTL_FRAMES        = 20  
VEL_SMOOTH_FRAMES       = 8
KALMAN_DT               = 1.0 / 30.0
KALMAN_PROC_NOISE       = 0.05
KALMAN_MEAS_NOISE       = 2.0
PREDICT_SECS            = 0.25
MAX_RANGE               = 15.0
MAX_SPEED               = 10.0
BEHAV_AGGRESSIVE_THR    = -2.0
BEHAV_APPROACH_THR      = -0.5
BEHAV_LEAVE_THR         =  0.5
BEHAV_HOVER_LAT_THR     =  20.0
W_APPROACH              = 0.35
W_DISTANCE              = 0.25
W_DIRECTION             = 0.20
W_STABILITY             = 0.20
BEHAV_MULT = {
    "AGGRESSIVE":  1.5,
    "APPROACHING": 1.2,
    "HOVERING":    1.0,
    "LEAVING":     0.4,
}
STICKER_CYAN_LO         = np.array([ 88, 100, 100], dtype=np.uint8)
STICKER_CYAN_HI         = np.array([108, 255, 255], dtype=np.uint8)
STICKER_YELLOW_LO       = np.array([ 15,  60,  80], dtype=np.uint8)
STICKER_YELLOW_HI       = np.array([ 33, 255, 255], dtype=np.uint8)
STICKER_CYAN_MIN_FRAC   = 0.08
STICKER_YELLOW_MIN_FRAC = 0.03


def estimate_distance(bbox_w_px, cam_w):
    if bbox_w_px <= 0:
        return 0.0
    fx = (cam_w / 2.0) / math.tan(math.radians(HFOV_DEG / 2.0))
    return (DRONE_REAL_WIDTH_M * fx) / bbox_w_px


def make_kalman(x, y, vx=0.0, vy=0.0):
    kf    = KalmanFilter(dim_x=4, dim_z=2)
    dt    = KALMAN_DT
    kf.F  = np.array([[1, 0, dt, 0],
                      [0, 1,  0, dt],
                      [0, 0,  1,  0],
                      [0, 0,  0,  1]], dtype=float)
    kf.H  = np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0]], dtype=float)
    q     = KALMAN_PROC_NOISE
    kf.Q  = np.diag([q, q, q * 10, q * 10])
    kf.R  = np.eye(2) * KALMAN_MEAS_NOISE
    kf.P  = np.eye(4) * 10.0
    kf.x  = np.array([[x], [y], [vx], [vy]], dtype=float)
    return kf


def predict_future_pos(kf, secs):
    steps  = max(1, int(round(secs / KALMAN_DT)))
    dt     = KALMAN_DT
    F_step = np.array([[1, 0, dt, 0],
                       [0, 1,  0, dt],
                       [0, 0,  1,  0],
                       [0, 0,  0,  1]], dtype=float)
    x = kf.x.copy()
    for _ in range(steps):
        x = F_step @ x
    return float(x[0][0]), float(x[1][0])


class DroneTracker:
    def __init__(self):
        self._kfilters  = {}
        self._tracks    = {}
        self._stable    = {}
        self._last_seen = {}
        self._last_bbox = {}
        self._next_id   = 0
        self._frame_ctr = 0

    def _new_id(self):
        tid = self._next_id
        self._next_id += 1
        return tid

    def _center(self, bbox):
        x, y, bw, bh = bbox
        return x + bw / 2.0, y + bh / 2.0

    def update(self, raw_targets, timestamp):
        self._frame_ctr += 1

        matched  = {}
        used_ids = set()

        for ni, tgt in enumerate(raw_targets):
            ncx, ncy   = self._center(tgt["bbox"])
            best_id    = None
            best_d     = TRACK_MAX_DIST_PX
            for tid, hist in self._tracks.items():
                if not hist or tid in used_ids:
                    continue
                _, pcx, pcy, _ = hist[-1]
                d = math.hypot(ncx - pcx, ncy - pcy)
                if d < best_d:
                    best_d, best_id = d, tid
            if best_id is not None:
                matched[ni] = best_id
                used_ids.add(best_id)
            else:
                new_id = self._new_id()
                matched[ni] = new_id
                self._tracks[new_id]    = deque(maxlen=TRACK_HISTORY_LEN)
                self._stable[new_id]    = 0
                self._last_seen[new_id] = self._frame_ctr
                self._kfilters[new_id]  = make_kalman(ncx, ncy)

        matched_ids = set(matched.values())
        stale = [
            tid for tid, last in self._last_seen.items()
            if self._frame_ctr - last > TRACK_TTL_FRAMES and tid not in matched_ids
        ]
        for tid in stale:
            self._tracks.pop(tid, None)
            self._stable.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._last_bbox.pop(tid, None)
            self._kfilters.pop(tid, None)

        annotated = []
        for ni, tgt in enumerate(raw_targets):
            tid = matched[ni]
            if tid not in self._tracks:
                ncx2, ncy2 = self._center(tgt["bbox"])
                self._tracks[tid]    = deque(maxlen=TRACK_HISTORY_LEN)
                self._stable[tid]    = 0
                self._last_seen[tid] = self._frame_ctr
                self._kfilters[tid]  = make_kalman(ncx2, ncy2)

            ncx, ncy = self._center(tgt["bbox"])
            kf = self._kfilters[tid]
            kf.predict()
            kf.update(np.array([[ncx], [ncy]]))
            sx = float(np.asarray(kf.x).squeeze()[0])
            sy = float(np.asarray(kf.x).squeeze()[1])

            if tid in self._last_bbox:
                lx, ly, lbw, lbh = self._last_bbox[tid]
                nx, ny, nbw, nbh = tgt["bbox"]
                a = 0.6
                tgt["bbox"] = (
                    int(a * nx  + (1 - a) * lx),
                    int(a * ny  + (1 - a) * ly),
                    int(a * nbw + (1 - a) * lbw),
                    int(a * nbh + (1 - a) * lbh),
                )

            self._last_bbox[tid]    = tgt["bbox"]
            self._last_seen[tid]    = self._frame_ctr
            self._stable[tid]       = self._stable.get(tid, 0) + 1
            self._tracks[tid].append((timestamp, sx, sy, tgt["dist"]))

            hist = self._tracks[tid]
            if len(hist) >= 3:
                window     = list(hist)[-VEL_SMOOTH_FRAMES:]
                dt_hist    = window[-1][0] - window[0][0]
                if dt_hist > 0:
                    radial_vel  = (window[-1][3] - window[0][3]) / dt_hist
                    lateral_vel = (window[-1][1] - window[0][1]) / dt_hist
                else:
                    radial_vel = lateral_vel = 0.0
            else:
                radial_vel = lateral_vel = 0.0

            if radial_vel < BEHAV_AGGRESSIVE_THR:
                behavior = "AGGRESSIVE"
            elif radial_vel < BEHAV_APPROACH_THR:
                behavior = "APPROACHING"
            elif radial_vel > BEHAV_LEAVE_THR:
                behavior = "LEAVING"
            elif abs(radial_vel) < abs(BEHAV_APPROACH_THR) and abs(lateral_vel) < BEHAV_HOVER_LAT_THR:
                behavior = "HOVERING"
            else:
                behavior = "APPROACHING"

            pred_cx, pred_cy = predict_future_pos(kf, PREDICT_SECS)

            tgt["id"]            = tid
            tgt["stable_frames"] = self._stable[tid]
            tgt["radial_vel"]    = radial_vel
            tgt["lateral_vel"]   = lateral_vel
            tgt["behavior"]      = behavior
            tgt["kalman_cx"]     = sx
            tgt["kalman_cy"]     = sy
            tgt["pred_cx"]       = pred_cx
            tgt["pred_cy"]       = pred_cy
            annotated.append(tgt)

        return annotated


def prioritize_targets(targets):
    for tgt in targets:
        dist_m      = tgt.get("dist",          0.0)
        radial_vel  = tgt.get("radial_vel",    0.0)
        lateral_vel = tgt.get("lateral_vel",   0.0)
        yaw_rad     = math.radians(tgt.get("yaw", 0.0))
        stable_fr   = tgt.get("stable_frames", 1)
        behavior    = tgt.get("behavior",      "HOVERING")

        dist_score     = 1.0 - min(max(dist_m  / MAX_RANGE, 0.0), 1.0)
        approach_score = min(max(-radial_vel    / MAX_SPEED, 0.0), 1.0)
        dir_score      = min(max(math.cos(yaw_rad), 0.0), 1.0)
        stab_score     = min(max(stable_fr      / STABLE_FRAMES, 0.0), 1.0)

        base  = (W_APPROACH  * approach_score +
                 W_DISTANCE  * dist_score     +
                 W_DIRECTION * dir_score      +
                 W_STABILITY * stab_score)
        score = min(base * BEHAV_MULT.get(behavior, 1.0), 1.0)

        tgt["threat_score"] = score
        tgt["speed_m_s"]    = math.hypot(radial_vel, lateral_vel)

    return sorted(targets, key=lambda t: t["threat_score"], reverse=True)


def is_sticker_present(frame_bgr, x1, y1, bw, bh):
    fh, fw = frame_bgr.shape[:2]
    pad_x  = int(bw * 0.10)
    pad_b  = int(bh * 0.30)
    cx1    = max(0,  x1 - pad_x)
    cy1    = max(0,  y1)
    cx2    = min(fw, x1 + bw + pad_x)
    cy2    = min(fh, y1 + bh + pad_b)

    if cx2 - cx1 < 10 or cy2 - cy1 < 10:
        return False

    crop        = frame_bgr[cy1:cy2, cx1:cx2]
    hsv         = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    total       = hsv.shape[0] * hsv.shape[1]
    cyan_mask   = cv2.inRange(hsv, STICKER_CYAN_LO,   STICKER_CYAN_HI)
    yellow_mask = cv2.inRange(hsv, STICKER_YELLOW_LO, STICKER_YELLOW_HI)
    cyan_frac   = cv2.countNonZero(cyan_mask)   / total
    yellow_frac = cv2.countNonZero(yellow_mask) / total

    if not (cyan_frac >= STICKER_CYAN_MIN_FRAC and yellow_frac >= STICKER_YELLOW_MIN_FRAC):
        return False

    ch, cw   = hsv.shape[:2]
    hy, hx   = max(1, ch // 2), max(1, cw // 2)
    QUAD_MIN = 0.05
    quads = [
        (cyan_mask[:hy, :hx],  yellow_mask[:hy, :hx],  hy * hx),
        (cyan_mask[:hy, hx:],  yellow_mask[:hy, hx:],  hy * (cw - hx)),
        (cyan_mask[hy:, :hx],  yellow_mask[hy:, :hx],  (ch - hy) * hx),
        (cyan_mask[hy:, hx:],  yellow_mask[hy:, hx:],  (ch - hy) * (cw - hx)),
    ]
    return any(
        qt > 0
        and cv2.countNonZero(qc) / qt >= QUAD_MIN
        and cv2.countNonZero(qy) / qt >= QUAD_MIN
        for qc, qy, qt in quads
    )
