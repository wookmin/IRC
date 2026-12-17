"""8단계 테스트: 카메라 움직임 보정(GMC 대체/보조, 식별기 예측 이동), 평가 지표."""
import csv
import json
import math

import numpy as np
import pytest

from robocam.config import load_config
from robocam.control.servo import ego_shift_px
from robocam.evaluate import evaluate
from robocam.identity.identifier import TargetIdentifier
from robocam.vision.camera_model import PinholeModel
from robocam.vision.gmc import MaskedSparseFlowGMC


def test_ego_shift_matches_calibration_measurement():
    """6단계 실측: joint1 +3.08° → 배경 dx +78.8px, joint4 +2.99° → dy -79.0px (pan_dir=tilt_dir=-1, f≈1530)."""
    cam = PinholeModel(1920, 1080, 64.22, measured=True)
    q0 = {"joint1": 0.0, "joint4": 0.0}
    dx, dy = ego_shift_px(q0, {"joint1": math.radians(3.08), "joint4": 0.0}, cam, -1, -1)
    assert dx == pytest.approx(78.8, rel=0.05) and dy == 0
    dx, dy = ego_shift_px(q0, {"joint1": 0.0, "joint4": math.radians(2.99)}, cam, -1, -1)
    assert dy == pytest.approx(-79.0, rel=0.05)


def _textured(seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((540, 960, 3), np.uint8)
    for _ in range(300):
        x, y = rng.integers(0, 960), rng.integers(0, 540)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(5, 40)), int(y + rng.integers(5, 40))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def test_gmc_external_fallback_and_replace():
    import cv2
    a = _textured()
    b = cv2.warpAffine(a, np.float32([[1, 0, 12], [0, 1, 0]]), (960, 540))
    ext = np.array([[1, 0, 30.0], [0, 1, 0]])
    g = MaskedSparseFlowGMC()
    g.apply(a)
    g.external = ext                                  # fallback: 광류 성공 → 광류 값
    H = g.apply(b)
    assert H[0, 2] == pytest.approx(12, abs=1) and g.external is None
    g.external, g.external_mode = ext, "replace"
    H = g.apply(b)
    assert H[0, 2] == 30.0
    blank = np.full((540, 960, 3), 90, np.uint8)      # 광류 실패 → 관절 값
    g2 = MaskedSparseFlowGMC()
    g2.apply(blank)
    g2.external = ext
    H = g2.apply(blank)
    assert H[0, 2] == 30.0 and g2.last.ok


def test_identifier_prediction_follows_camera_motion():
    ident = TargetIdentifier(load_config().identity, [])
    ident.kf.update(np.array([1000.0, 500.0]), 0.0)
    ident.kf.update(np.array([1000.0, 500.0]), 0.033)
    ident.apply_camera_motion(np.array([[1, 0, -150.0], [0, 1, 20.0]]))
    p = ident.kf.position()
    assert p[0] == pytest.approx(850, abs=1) and p[1] == pytest.approx(520, abs=1)


def _write_log(d, rows):
    cols = ["t", "frame_id", "mode", "id_status", "track_id", "head_x", "head_y", "err_x_deg", "err_y_deg",
            "goal_j1_deg", "goal_j4_deg", "cmd_j1_deg", "cmd_j4_deg", "meas_j1_deg", "meas_j4_deg", "moving",
            "cap_to_cmd_ms", "reason", "events"]
    with open(d / "track_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    (d / "track_stats.json").write_text(json.dumps({"motion": True}))


def test_evaluate_separates_switch_from_steady_error(tmp_path):
    rows = []
    for k in range(300):                               # 10초, 5초에 대상 전환 (오차 20° → 1초에 걸쳐 0)
        t = k / 30
        if t < 5:
            ex, tid = 0.5 * math.sin(k), 1
        else:
            ex, tid = max(20 - 20 * (t - 5), 0.3), 2
        rows.append({"t": f"{t:.3f}", "mode": "TRACKING", "id_status": "confirmed", "track_id": tid,
                     "err_x_deg": ex, "err_y_deg": 0.2, "moving": int(5 <= t < 6),
                     "events": "user_select:2" if k == 150 else ""})
    _write_log(tmp_path, rows)
    m = evaluate(tmp_path)
    assert len(m.steps) == 1 and m.steps[0]["user"] and m.steps[0]["to_track"] == 2
    assert m.steps[0]["settle_s"] == pytest.approx(0.9, abs=0.1)
    assert m.steady_err_x["p95"] < 1.0                  # 전환 직후 1.5초는 정상 오차에서 제외
    assert m.within_deadband_ratio == pytest.approx(1.0)


def test_evaluate_lost_and_safe_stop(tmp_path):
    modes = ["TRACKING"] * 30 + ["LOST"] * 60 + ["TRACKING"] * 30 + ["SAFE_STOP"] * 30
    rows = [{"t": f"{k / 30:.3f}", "mode": md, "track_id": 1 if md == "TRACKING" else "",
             "err_x_deg": 0.3 if md == "TRACKING" else "", "moving": 0,
             "reason": "비상 정지 키" if md == "SAFE_STOP" else ""} for k, md in enumerate(modes)]
    _write_log(tmp_path, rows)
    m = evaluate(tmp_path)
    assert m.lost_episodes_s and m.lost_episodes_s[0] == pytest.approx(2.0, abs=0.05)
    assert m.safe_stops and m.safe_stops[0]["reason"] == "비상 정지 키"
