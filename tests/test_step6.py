"""6단계 테스트: 화면 이동 추정, 보정 계산, 한계 밖 복귀 모드."""
import math

import cv2
import numpy as np
import pytest

from robocam.calib.visual import AxisMeasure, Shift, compute_calib, estimate_shift
from robocam.robot.safety import JointLimit, SafetyLimiter


def textured(seed=0, w=1920, h=1080):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    for _ in range(400):
        x, y = rng.integers(0, w), rng.integers(0, h)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(10, 80)), int(y + rng.integers(10, 80))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def test_estimate_shift_translation_and_rotation():
    img = textured()
    b = cv2.warpAffine(img, np.float32([[1, 0, 25], [0, 1, -40]]), (1920, 1080))
    s = estimate_shift(img, b)
    assert s.ok and s.dx == pytest.approx(25, abs=0.5) and s.dy == pytest.approx(-40, abs=0.5)
    r = cv2.warpAffine(img, cv2.getRotationMatrix2D((960, 540), 3.0, 1.0), (1920, 1080))
    s = estimate_shift(img, r)
    assert abs(s.dx) < 1 and abs(s.dy) < 1 and abs(abs(s.rot_deg) - 3.0) < 0.1


def test_estimate_shift_blank_image_not_ok():
    z = np.full((1080, 1920, 3), 128, np.uint8)
    assert not estimate_shift(z, z).ok


def _m(joint, delta, dx, dy):
    return AxisMeasure(joint, delta, Shift(dx, dy, 0.0, 200, 220))


def synth(f=1371.0, pan_sign=+1, tilt_sign=+1, roll_deg=0.0, pitch=0.0):
    """joint1 + 회전 → 배경 dx = -pan_sign·f·tan(Δcosθ), joint4 + → 배경 dy = +tilt_sign·f·tan(Δ). 롤만큼 회전."""
    r = math.radians(roll_deg)
    R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
    out = {"pan": [], "tilt": []}
    for d in (3.0, -3.0):
        p = np.array([-pan_sign * f * math.tan(math.radians(d * math.cos(math.radians(pitch)))), 0])
        t = np.array([0, tilt_sign * f * math.tan(math.radians(d))])
        out["pan"].append(_m("joint1", d, *(R @ p)))
        out["tilt"].append(_m("joint4", d, *(R @ t)))
    return out


@pytest.mark.parametrize("pan_sign,tilt_sign", [(1, 1), (-1, 1), (1, -1)])
def test_compute_calib_signs_and_fov(pan_sign, tilt_sign):
    s = synth(pan_sign=pan_sign, tilt_sign=tilt_sign)
    c = compute_calib(s["pan"], s["tilt"], 1920, 1080, 0.0)
    assert c.pan_dir == pan_sign and c.tilt_dir == tilt_sign
    assert c.focal_px == pytest.approx(1371, rel=0.01)
    assert c.hfov_deg == pytest.approx(2 * math.degrees(math.atan(960 / 1371)), rel=0.01)
    assert abs(c.roll_deg) < 0.5
    assert c.pan_gain_ratio == pytest.approx(1.0, abs=0.02) and not c.notes


def test_compute_calib_detects_roll_and_pitch_effect():
    s = synth(roll_deg=8.0, pitch=30.0)
    c = compute_calib(s["pan"], s["tilt"], 1920, 1080, 30.0)
    assert abs(abs(c.roll_deg) - 8.0) < 0.5 and any("기울어" in n for n in c.notes)
    assert c.pan_gain_ratio == pytest.approx(1.0, abs=0.03)


def test_compute_calib_rejects_static_camera():
    s = {"pan": [_m("joint1", 3, 0.1, 0)], "tilt": [_m("joint4", 3, 0, 0.0)]}
    with pytest.raises(ValueError):
        compute_calib(s["pan"], s["tilt"], 1920, 1080, 0.0)


# ---------------------------------------------------------------- 한계 밖 복귀
def _lim():
    return {"j": JointLimit(math.radians(-100), math.radians(100), math.radians(30), math.radians(120))}


def test_recover_off_jumps_are_prevented_by_refusal_not_motion():
    s = SafetyLimiter(_lim(), recover=False)
    q = s.step({"j": math.radians(-110)}, {"j": math.radians(-110)}, 0.01)
    assert math.degrees(q["j"]) == pytest.approx(-100)      # recover 꺼짐: 한계로 잘림 (그래서 루프가 시작을 거부함)


def test_recover_moves_inward_only_and_slowly():
    s = SafetyLimiter(_lim(), recover=True, recover_scale=0.3)
    q = {"j": math.radians(-110)}
    # 바깥쪽 목표는 무시 (현재 위치 유지)
    q2 = s.step(q, {"j": math.radians(-150)}, 0.01)
    assert q2["j"] == pytest.approx(q["j"])
    traj = [q["j"]]
    for _ in range(300):
        q = s.step(q, {"j": math.radians(0)}, 0.01)
        traj.append(q["j"])
        if q["j"] > math.radians(-100):
            break
    v = np.degrees(np.diff(traj)) / 0.01
    assert v.min() >= -1e-9                                  # 바깥쪽으로 한 번도 안 감
    assert v.max() <= 30 * 0.3 + 1e-6                         # 한계 밖에서는 감속
    assert math.degrees(q["j"]) > -100
    for _ in range(500):
        q = s.step(q, {"j": math.radians(0)}, 0.01)
    assert math.degrees(q["j"]) == pytest.approx(0, abs=0.05)
    q = s.step(q, {"j": math.radians(-150)}, 0.01)            # 안에 들어온 뒤엔 원래 한계로 클램프
    for _ in range(2000):
        q = s.step(q, {"j": math.radians(-150)}, 0.01)
    assert math.degrees(q["j"]) == pytest.approx(-100, abs=0.05)


# ---------------------------------------------------------------- teach-ready
def _teach():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("step6", Path(__file__).parent.parent / "scripts/step6_calibrate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.teach_ready


def test_teach_ready_torque_off_then_on_and_rejects_out_of_limits():
    from robocam.config import load_config
    from robocam.robot.driver import DynamixelDriver
    from robocam.robot.safety import build_limits
    from robocam.robot.units import ADDR
    from test_step4 import TorqueBus, full_cfg

    cfg = full_cfg()                                     # 한계 ±90°
    bus = TorqueBus(on={11, 12, 13, 14})
    bus.ticks[12] = 2048 - 1200                          # joint2 ≈ -105° (한계 밖)
    d = DynamixelDriver(cfg.robot, allow_motion=True, bus=bus)
    d.connect()
    presses = iter([False, True, "fix", False, True])

    def wait_enter():
        k = next(presses)
        if k == "fix":                                   # 사용자가 자세를 한계 안으로 고침
            bus.ticks[12] = 2048 - 300
            return False
        return k
    q = _teach()(d, list(cfg.robot.control_joints), build_limits(cfg.robot), wait_enter, show=lambda x: None)
    assert q is not None and math.degrees(q["joint2"]) == pytest.approx(-26.4, abs=0.1)
    tw = [w for w in bus.writes if w[0] == "write" and w[2] == ADDR["torque_enable"][0]]
    assert [w[3] for w in tw[:4]] == [0, 0, 0, 0] and [w[3] for w in tw[4:]] == [1, 1, 1, 1]
    assert bus.on == {11, 12, 13, 14}
    goal = [w for w in bus.writes if w[0] == "sync" and w[1] == ADDR["goal_position"][0]][-1][2]
    assert goal[12] == 2048 - 300                       # 토크 켜기 전 목표 = 현재 위치


def test_teach_ready_cancel_returns_none():
    from robocam.robot.driver import DynamixelDriver
    from robocam.robot.safety import build_limits
    from test_step4 import TorqueBus, full_cfg
    cfg = full_cfg()
    bus = TorqueBus(on={11, 12, 13, 14})
    d = DynamixelDriver(cfg.robot, allow_motion=True, bus=bus)
    d.connect()
    assert _teach()(d, list(cfg.robot.control_joints), build_limits(cfg.robot), lambda: None, show=lambda x: None) is None
