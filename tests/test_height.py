"""높이 보조 테스트: 손목 IK, 피치 관절 합 서보, 얼굴 높이 변화에 따른 j2·j3 폐루프 시뮬레이션, verify-pitch 판정."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from robocam.config import load_config
from robocam.control.servo import PanTiltServo, ego_shift_px
from robocam.robot.kinematics import camera_pitch, elbow_sign, forward, ik_wrist, wrist_rz
from robocam.robot.safety import JointLimit, SafetyLimiter
from robocam.vision.camera_model import PinholeModel

R = math.radians
J = ["joint1", "joint2", "joint3", "joint4"]
# 팔꿈치를 굽힌 작업 자세 (손목 위아래 여유가 있음)
READY = {"joint1": 0.0, "joint2": R(10), "joint3": R(20), "joint4": R(-30)}
LIMS = {"joint1": JointLimit(R(-160), R(160), R(40), R(240)), "joint2": JointLimit(R(-100), R(100), R(30), R(120)),
        "joint3": JointLimit(R(-110), R(80), R(30), R(120)), "joint4": JointLimit(R(-90), R(100), R(60), R(240))}


def scfg(verified=True, height=True, **sets):
    over = ["servo.pan_dir=-1", "servo.tilt_dir=-1",
            f"servo.calib_pitch_deg={math.degrees(camera_pitch(READY))}",
            f"servo.pitch_joints_verified={str(verified).lower()}", f"servo.height.enabled={str(height).lower()}"]
    over += [f"servo.{k}={v}" for k, v in sets.items()]
    return load_config(overrides=over).servo


@pytest.mark.parametrize("q2,q3", [(10, 20), (-30, -40), (3.2, -84.1), (40, -10), (-20, 60)])
def test_ik_round_trip(q2, q3):
    q = {"joint1": 0.0, "joint2": R(q2), "joint3": R(q3), "joint4": 0.0}
    r, z = wrist_rz(q)
    s = ik_wrist(r, z, elbow_sign(q), max_ratio=1.0)
    assert s is not None
    assert math.degrees(s[0]) == pytest.approx(q2, abs=0.05) and math.degrees(s[1]) == pytest.approx(q3, abs=0.05)


def test_ik_unreachable():
    assert ik_wrist(0.0, 0.077 + 0.26, 1) is None


def camera_px(q, face, cam):
    """수직 평면: 얼굴 (r, z) 를 카메라(도구 끝, 피치 camera_pitch)에서 본 화면 y (위가 작음)."""
    p = forward(q)
    ang = math.atan2(face[1] - p[2], face[0] - math.hypot(p[0], p[1])) - camera_pitch(q)
    return np.array([cam.cx, cam.cy - cam.f * math.tan(ang)])


def simulate(face_fn, seconds=12.0, delay=0.1, **kw):
    cam = PinholeModel(1920, 1080, 64.2, measured=True)
    sc = scfg(aim_y=0.5, **kw)
    servo = PanTiltServo(sc, cam, READY, limits=LIMS)
    lim = SafetyLimiter({j: JointLimit(LIMS[j].lo, LIMS[j].hi, LIMS[j].vmax, LIMS[j].amax) for j in J})
    q = dict(READY)
    hist = [(0.0, dict(q))]
    servo.set_goal(READY)
    goal = dict(READY)
    dt = 0.01
    out = []
    for k in range(int(seconds / dt)):
        t = k * dt
        if k % 3 == 0 and t >= delay:
            t_img = t - delay
            q_img = min(hist, key=lambda h: abs(h[0] - t_img))[1]
            servo.measure(camera_px(q_img, face_fn(t_img), cam), t_img, q_img)
            goal = servo.command(t, q, READY) or goal
        q = lim.step(q, goal, dt)
        hist.append((t + dt, dict(q)))
        if len(hist) > 100:
            hist.pop(0)
        out.append((t, dict(q), camera_px(q, face_fn(t), cam)[1] - cam.cy))
    return servo, out


def test_face_rises_wrist_follows_and_pitch_returns():
    r0, z0 = wrist_rz(READY)
    p0 = forward(READY)
    face = (p0[0] + 1.0, p0[2])                         # 정면 1m, 카메라 높이
    up = (face[0], face[1] + 0.12)                       # 2초 뒤 12cm 위로 (일어섬)
    servo, out = simulate(lambda t: face if t < 2 else up)
    q_end = out[-1][1]
    r_end, z_end = wrist_rz(q_end)
    assert z_end - z0 > 0.06                             # 손목이 6cm 넘게 올라감
    assert abs(r_end - r0) < 0.01                        # 수평 거리 유지
    # 카메라 피치가 작업 자세 근처로 되돌아옴 (높이 보조 멈춤 범위 안 + 여유)
    assert abs(math.degrees(camera_pitch(q_end) - camera_pitch(READY))) < 3.5
    assert abs(out[-1][2]) < 60                          # 얼굴이 화면 중앙 근처 (±2.2°)
    for _, q, _ in out:                                 # 관절 한계 안
        assert all(LIMS[j].lo <= q[j] <= LIMS[j].hi for j in J)


def test_face_lowers_wrist_goes_down():
    p0 = forward(READY)
    servo, out = simulate(lambda t: (p0[0] + 1.0, p0[2] - (0.15 if t > 1 else 0)))
    assert wrist_rz(out[-1][1])[1] - wrist_rz(READY)[1] < -0.06


def test_height_limited_by_up_m():
    p0 = forward(READY)
    servo, out = simulate(lambda t: (p0[0] + 1.0, p0[2] + 0.5), seconds=15, **{"height.up_m": 0.03})
    assert wrist_rz(out[-1][1])[1] - wrist_rz(READY)[1] <= 0.03 + 1e-3


def test_unverified_keeps_j2_j3_fixed():
    p0 = forward(READY)
    servo, out = simulate(lambda t: (p0[0] + 1.0, p0[2] + 0.12), verified=False)
    assert not servo.height_on and servo.pitch_joints == ("joint4",)
    q = out[-1][1]
    assert q["joint2"] == pytest.approx(READY["joint2"]) and q["joint3"] == pytest.approx(READY["joint3"])
    assert abs(out[-1][2]) < 60                          # joint4 로만 따라감


def test_height_disabled_keeps_j2_j3_fixed():
    p0 = forward(READY)
    servo, out = simulate(lambda t: (p0[0] + 1.0, p0[2] + 0.12), height=False)
    assert servo.use_sum and not servo.height_on
    assert out[-1][1]["joint2"] == pytest.approx(READY["joint2"])


def test_pan_range_clamped_to_joint_limits():
    cam = PinholeModel(1920, 1080, 64.2, measured=True)
    servo = PanTiltServo(scfg(pan_range_deg=170), cam, READY, limits=LIMS)
    servo.set_goal(READY)
    for k in range(10):
        servo.f_pan.x, servo.f_pan.v, servo.f_pan.t = R(175), 0.0, 0.0
        servo.f_tilt.x, servo.f_tilt.v, servo.f_tilt.t = servo.S_ready, 0.0, 0.0
        g = servo.command(0.01 * k, READY, READY)
    assert math.degrees(g["joint1"]) == pytest.approx(159, abs=0.01)


def test_ego_shift_uses_pitch_joint_sum():
    cam = PinholeModel(1920, 1080, 64.2, measured=True)
    a = {"joint1": 0, "joint2": 0, "joint3": 0, "joint4": 0}
    b = {"joint1": 0, "joint2": R(2), "joint3": 0, "joint4": R(-2)}  # 피치 그대로
    assert ego_shift_px(a, b, cam, -1, -1, pitch_joints=("joint2", "joint3", "joint4"))[1] == pytest.approx(0)
    assert abs(ego_shift_px(a, b, cam, -1, -1)[1]) > 40


def test_judge_pitch():
    spec = importlib.util.spec_from_file_location("s6", Path(__file__).parent.parent / "scripts/step6_calibrate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ok, ratio = m.judge_pitch({"joint4": -150, "joint2": -160, "joint3": -140}, {"joint4": 6, "joint2": 6, "joint3": 6})
    assert ok and ratio["joint2"] == pytest.approx(160 / 150)
    ok, _ = m.judge_pitch({"joint4": -150, "joint2": 150, "joint3": -140}, {"joint4": 6, "joint2": 6, "joint3": 6})
    assert not ok


def test_go_pose_coordinated_speed():
    spec = importlib.util.spec_from_file_location("s6b", Path(__file__).parent.parent / "scripts/step6_calibrate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    p = m.parse_pose("joint2=-30, joint3=20")
    assert p["joint2"] == pytest.approx(R(-30))
    cur = {"joint1": 0.0, "joint2": R(0), "joint3": R(-100), "joint4": R(100)}
    tgt = {"joint1": 0.0, "joint2": R(-30), "joint3": R(20), "joint4": R(10)}
    v = m.coordinated_vmax(cur, tgt, 10, {j: R(30) for j in cur})
    assert math.degrees(v["joint3"]) == pytest.approx(10)
    assert math.degrees(v["joint2"]) == pytest.approx(2.5) and math.degrees(v["joint4"]) == pytest.approx(7.5)
    assert math.degrees(v["joint1"]) == pytest.approx(0.5)
