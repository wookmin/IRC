"""7단계 테스트: 지연이 있는 폐루프 시뮬레이션, 부호, 데드밴드, 상태 머신, 촬영 시점 자세 보간."""
import math
import time

import numpy as np
import pytest

from robocam.config import load_config
from robocam.control.servo import AlphaBeta, PanTiltServo
from robocam.control.supervisor import Mode, Supervisor
from robocam.robot.driver import DryRunDriver
from robocam.robot.loop import MotorLoop
from robocam.robot.safety import JointLimit, SafetyLimiter
from robocam.types import IdentityStatus
from robocam.vision.camera_model import PinholeModel

J = ["joint1", "joint2", "joint3", "joint4"]
R = math.radians


def cfg(pan_dir=-1, tilt_dir=-1, **sets):
    over = [f"servo.pan_dir={pan_dir}", f"servo.tilt_dir={tilt_dir}", "servo.calib_pitch_deg=0"]
    over += [f"servo.{k}={v}" for k, v in sets.items()]
    return load_config(overrides=over).servo


READY = {"joint1": R(-10), "joint2": R(-30), "joint3": R(-16), "joint4": R(50)}


class World:
    """머리가 세계 각도 (pan_w, tilt_w) 에 있을 때, 관절 q 인 카메라에 보이는 픽셀 (보정 부호 -1,-1 가정).
    화면 오른쪽 오차 ex → joint1 += pan_dir·ex 이므로, 머리 방향 joint1 각 = q1 + pan_dir·ex → ex = (W1 - q1)/pan_dir."""

    def __init__(self, cam, pan_dir=-1, tilt_dir=-1):
        self.cam, self.pd, self.td = cam, pan_dir, tilt_dir

    def pixel(self, q, w1, w4):
        ex = (w1 - q["joint1"]) / self.pd
        ey = (w4 - q["joint4"]) / self.td
        aim_ax, aim_ay = self.cam.angles(0.5 * self.cam.w, 0.45 * self.cam.h)
        x = self.cam.cx + self.cam.f * math.tan(ex + aim_ax)
        y = self.cam.cy - self.cam.f * math.tan(ey + aim_ay)
        return np.array([x, y])


def simulate(target_fn, seconds=6.0, delay=0.10, pan_dir=-1, tilt_dir=-1, **sets):
    """30Hz 비전(지연 delay) + 100Hz 모터(속도·가속도 제한). 반환: (시각, 실제 q1, 머리 W1) 배열."""
    cam = PinholeModel(1920, 1080, 64.2, measured=True)
    sc = cfg(pan_dir, tilt_dir, **sets)
    servo = PanTiltServo(sc, cam, READY)
    world = World(cam, pan_dir, tilt_dir)
    lim = {j: JointLimit(R(-170), R(170), R(40 if j == "joint1" else 30), R(240)) for j in J}
    limiter = SafetyLimiter(lim)
    q = dict(READY)
    hist = [(0.0, dict(q))]
    servo.set_goal(READY)
    goal = dict(READY)
    out = []
    dt = 0.01
    for k in range(int(seconds / dt)):
        t = k * dt
        if k % 3 == 0 and t >= delay:            # 30Hz: t-delay 에 찍힌 사진이 지금 도착
            t_img = t - delay
            q_img = min(hist, key=lambda h: abs(h[0] - t_img))[1]
            w1, w4 = target_fn(t_img)
            px = world.pixel(q_img, w1, w4)
            servo.measure(px, t_img, q_img)
            goal = servo.command(t, q, READY) or goal
        q = limiter.step(q, goal, dt)
        hist.append((t + dt, dict(q)))
        if len(hist) > 100:
            hist.pop(0)
        out.append((t, q["joint1"], target_fn(t)[0], q["joint4"], target_fn(t)[1]))
    return np.array(out)


def test_static_target_converges_without_overshoot():
    W1, W4 = R(10), R(55)
    o = simulate(lambda t: (W1, W4))
    assert abs(o[-1, 1] - W1) < R(1.2) and abs(o[-1, 3] - W4) < R(1.2)
    overshoot = max(o[:, 1].max() - W1, 0)                 # 시작 -10° → 10° 로 증가
    assert overshoot < R(1.5)
    # 마지막 2초 동안 떨림 없음
    tail = o[o[:, 0] > 4.0]
    assert np.ptp(tail[:, 1]) < R(0.3) and np.ptp(tail[:, 3]) < R(0.3)


@pytest.mark.parametrize("pan_dir,tilt_dir", [(-1, -1), (1, 1), (1, -1)])
def test_sign_from_calibration_is_respected(pan_dir, tilt_dir):
    o = simulate(lambda t: (R(-25), R(45)), pan_dir=pan_dir, tilt_dir=tilt_dir)
    assert abs(o[-1, 1] - R(-25)) < R(1.2) and abs(o[-1, 3] - R(45)) < R(1.2)


def test_moving_target_lag_is_small_thanks_to_prediction():
    rate = R(15)                                            # 15°/s 로 걷는 사람
    o = simulate(lambda t: (R(-10) + rate * min(t, 4.0), R(50)), seconds=5.0)
    mid = o[(o[:, 0] > 2.0) & (o[:, 0] < 3.8)]
    lag = np.degrees(np.abs(mid[:, 2] - mid[:, 1]))
    assert lag.mean() < 2.5                                 # 지연 0.1s × 15°/s = 1.5° 를 예측이 상쇄
    o2 = simulate(lambda t: (R(-10) + rate * min(t, 4.0), R(50)), seconds=5.0, lead_s=0.0, beta=0.0)
    mid2 = o2[(o2[:, 0] > 2.0) & (o2[:, 0] < 3.8)]
    assert lag.mean() < np.degrees(np.abs(mid2[:, 2] - mid2[:, 1])).mean()


def test_large_vision_delay_still_stable():
    o = simulate(lambda t: (R(20), R(50)), delay=0.25, seconds=8.0)
    tail = o[o[:, 0] > 6.0]
    assert abs(tail[-1, 1] - R(20)) < R(1.2) and np.ptp(tail[:, 1]) < R(0.3)


def test_deadband_ignores_small_sway():
    o = simulate(lambda t: (R(-10) + R(1.0) * math.sin(2 * math.pi * 1.5 * t), R(50)), seconds=4.0)
    assert np.degrees(np.ptp(o[:, 1])) < 0.5                # ±1° 흔들림에는 팔이 움직이지 않음


def test_pan_range_limit():
    o = simulate(lambda t: (R(120), R(50)), seconds=8.0, pan_range_deg=30)
    assert np.degrees(o[:, 1].max()) <= -10 + 30 + 1e-6


def test_alphabeta_resets_on_jump():
    f = AlphaBeta(0.5, 0.1, R(60), R(15))
    for k in range(10):
        f.update(R(1.0) * k, k * 0.033)
    f.update(R(90), 0.4)
    assert f.x == pytest.approx(R(90)) and f.v == 0


def test_servo_requires_calibration():
    with pytest.raises(ValueError):
        PanTiltServo(load_config().servo, PinholeModel(1920, 1080, 64), READY)


# ---------------------------------------------------------------- 상태 머신
def test_supervisor_flow():
    s = Supervisor(cfg())
    assert s.step(0, IdentityStatus.NONE, False, 0.03).action == "ready" and s.mode == Mode.INIT
    s.ready_done()
    assert s.step(0, IdentityStatus.NONE, False, 0.03).mode == Mode.OVERVIEW
    d = s.step(1, IdentityStatus.CONFIRMED, True, 0.03)
    assert d.mode == Mode.TRACKING and d.use_measurement and d.action == "servo"
    d = s.step(1.1, IdentityStatus.CONFIRMED, True, 0.5)            # 오래된 사진
    assert d.mode == Mode.TRACKING and not d.use_measurement
    assert s.step(2, IdentityStatus.OCCLUDED, True, 0.03).mode == Mode.OCCLUDED
    d = s.step(3, IdentityStatus.LOST, False, 0.03)
    assert d.mode == Mode.LOST and d.action == "hold"
    assert s.step(3 + 8.1, IdentityStatus.LOST, False, 0.03).action == "ready"
    s.paused = True
    assert s.step(12, IdentityStatus.CONFIRMED, True, 0.03).action == "hold"
    s.paused = False
    s.trip("비상 정지 키")
    for st in (IdentityStatus.CONFIRMED, IdentityStatus.NONE):
        d = s.step(13, st, True, 0.03)
        assert d.mode == Mode.SAFE_STOP and d.action == "none" and not d.use_measurement
    s.clear()
    assert s.step(14, IdentityStatus.CONFIRMED, True, 0.03).mode == Mode.TRACKING


# ---------------------------------------------------------------- 촬영 시점 자세
def test_pose_at_interpolates_measurements_and_extrapolates_with_commands():
    rc = load_config(overrides=["robot.read_every_n=2"]).robot
    drv = DryRunDriver(J, {j: 0.0 for j in J}, echo=False)
    lim = {j: JointLimit(R(-90), R(90), R(60), R(300)) for j in J}
    loop = MotorLoop(drv, SafetyLimiter(lim), rc).start()
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.6:
            loop.set_target({"joint1": R(20)})
            time.sleep(0.01)
        with loop._hist_lock:
            meas = list(loop._meas_hist)
        tm = (meas[-3][0] + meas[-2][0]) / 2
        q = loop.pose_at(tm)
        expect = (meas[-3][1]["joint1"] + meas[-2][1]["joint1"]) / 2
        assert q["joint1"] == pytest.approx(expect, abs=R(0.05))
        q_now = loop.pose_at(time.perf_counter())
        assert q_now["joint1"] == pytest.approx(loop.cmd["joint1"], abs=R(1.0))
    finally:
        loop.stop()
