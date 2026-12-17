"""4단계 테스트: 실제 버스 없이 가짜 버스·dry-run 드라이버로."""
import math
import time

import numpy as np
import pytest

from robocam.config import load_config
from robocam.robot.driver import CommError, DryRunDriver, DynamixelDriver, MotionNotAllowed
from robocam.robot.kinematics import forward
from robocam.robot.loop import LoopState, MotorLoop, OutOfLimits
from robocam.robot.safety import JointLimit, SafetyLimiter, build_limits, motion_blockers
from robocam.robot.units import ADDR, STATE_BLOCK, rad_to_tick, signed, tick_to_rad

J = ["joint1", "joint2", "joint3", "joint4"]


def full_cfg(**sets):
    over = ["robot.enable_motion=true"]
    for j in J:
        over += [f"robot.joint_limits_deg.{j}=[-90, 90]", f"robot.max_velocity_dps.{j}=60",
                 f"robot.max_accel_dps2.{j}=300"]
    over += [f"{k}={v}" for k, v in sets.items()]
    return load_config(overrides=over)


# ---------------------------------------------------------------- 단위·기구학
def test_tick_rad_roundtrip_and_signed():
    assert tick_to_rad(2048) == 0
    assert tick_to_rad(3072) == pytest.approx(math.pi / 2)
    for t in (0, 1000, 2048, 4095, -500, 6000):
        assert rad_to_tick(tick_to_rad(t)) == t
    assert signed(0xFFFFFFFF, 4) == -1 and signed(5, 4) == 5


def test_forward_kinematics_home():
    p = forward({j: 0.0 for j in J})
    assert p[0] == pytest.approx(0.274, abs=0.003) and p[1] == pytest.approx(0) and p[2] == pytest.approx(0.205, abs=0.003)


# ---------------------------------------------------------------- 구동 허용 조건
def test_motion_blocked_by_default():
    b = motion_blockers(load_config().robot)
    assert "robot.enable_motion=false" in b
    assert any("joint_limits_deg.joint1" in x for x in b)
    with pytest.raises(ValueError):
        build_limits(load_config().robot)


def test_motion_allowed_when_all_set():
    assert motion_blockers(full_cfg().robot) == []


def test_reversed_limit_blocks():
    cfg = full_cfg(**{"robot.joint_limits_deg.joint2": "[30, -30]"})
    assert any("joint2" in x for x in motion_blockers(cfg.robot))


# ---------------------------------------------------------------- 안전 제한기
def _lim(v=60, a=300, lo=-90, hi=90):
    return {"joint1": JointLimit(math.radians(lo), math.radians(hi), math.radians(v), math.radians(a))}


def simulate(lim, start, target, seconds, dt=0.01):
    s = SafetyLimiter(lim)
    q = {"joint1": math.radians(start)}
    out = [q["joint1"]]
    for _ in range(int(seconds / dt)):
        q = s.step(q, {"joint1": math.radians(target)}, dt)
        out.append(q["joint1"])
    return np.degrees(np.array(out)), s


def test_limiter_respects_velocity_and_acceleration():
    traj, _ = simulate(_lim(), 0, 80, 3.0)
    v = np.diff(traj) / 0.01
    a = np.diff(v) / 0.01
    assert np.abs(v).max() <= 60 + 1e-6
    # 목표 직전(0.01° 이내) 마지막 한 스텝은 목표에 정확히 붙이느라 가속도가 약간(≤15%) 넘을 수 있다
    big = np.abs(a) > 300 + 1e-3
    assert np.abs(a).max() <= 300 * 1.15 and big.sum() <= 1
    if big.any():
        assert abs(traj[np.argmax(big) + 1] - 80) < 0.05
    assert traj[-1] == pytest.approx(80, abs=0.05)                # 결국 도달하고 넘어가지 않음
    assert traj.max() <= 80 + 1e-6


def test_limiter_clamps_target_beyond_joint_limit():
    traj, s = simulate(_lim(hi=45), 0, 170, 4.0)
    assert traj.max() <= 45 + 1e-6 and traj[-1] == pytest.approx(45, abs=0.05)
    assert s.clamp_events > 0


def test_limiter_large_dt_does_not_jump():
    s = SafetyLimiter(_lim())
    q = s.step({"joint1": 0.0}, {"joint1": math.radians(80)}, dt=5.0)     # 루프가 5초 멈췄다 돌아옴
    assert math.degrees(q["joint1"]) < 1.0


def test_workspace_reject_keeps_previous():
    lim = {j: JointLimit(-math.pi, math.pi, math.radians(60), math.radians(300)) for j in J}
    ws = load_config(overrides=["robot.workspace.min_z_m=0.20"]).robot.workspace
    s = SafetyLimiter(lim, ws)
    cur = {j: 0.0 for j in J}                                            # z ≈ 0.205
    nxt = s.step(cur, {**cur, "joint2": math.radians(60)}, 0.5)          # 앞으로 숙이면 z 가 내려감
    for _ in range(200):
        nxt = s.step(nxt, {**cur, "joint2": math.radians(60)}, 0.01)
    assert forward(nxt)[2] >= 0.20 - 1e-6 and s.workspace_rejects > 0


# ---------------------------------------------------------------- 드라이버 (가짜 버스)
class FakeBus:
    def __init__(self, ticks=None, mode=4, torque=0, fail_reads=0):
        self.ticks = ticks or {11: 2048, 12: 1000, 13: 3000, 14: 2048, 15: 2048}
        self.mode, self.torque = mode, torque
        self.writes = []
        self.fail_reads = fail_reads

    def open(self): pass
    def close(self): pass
    def ping(self, i): return 1020

    def read(self, i, addr, size):
        if addr == ADDR["operating_mode"][0]:
            return self.mode
        if addr == ADDR["torque_enable"][0]:
            return self.torque
        return 0

    def write(self, i, addr, size, value):
        self.writes.append(("write", i, addr, value))

    def sync_read(self, addr, size, ids):
        if self.fail_reads:
            self.fail_reads -= 1
            raise CommError("timeout")
        assert (addr, size) == STATE_BLOCK
        return {i: (0).to_bytes(2, "little") + (0).to_bytes(4, "little") +
                (self.ticks[i] & 0xFFFFFFFF).to_bytes(4, "little") for i in ids}

    def sync_write(self, addr, size, values):
        self.writes.append(("sync", addr, dict(values)))


def test_readonly_driver_refuses_writes():
    bus = FakeBus()
    d = DynamixelDriver(load_config().robot, allow_motion=False, bus=bus)
    d.connect()
    st = d.read_state()
    assert st.ticks["joint2"] == 1000 and st.position["joint1"] == 0
    for fn in (lambda: d.write_positions({"joint1": 0.1}), lambda: d.set_torque(True),
               lambda: d.set_profile(10, 10)):
        with pytest.raises(MotionNotAllowed):
            fn()
    assert bus.writes == []


def test_driver_rejects_unexpected_operating_mode():
    d = DynamixelDriver(load_config().robot, bus=FakeBus(mode=1))     # 속도 모드
    with pytest.raises(CommError):
        d.connect()


def test_torque_on_syncs_goal_to_present_first_and_skips_gripper():
    bus = FakeBus()
    d = DynamixelDriver(full_cfg().robot, allow_motion=True, bus=bus)
    d.connect()
    d.set_torque(True)
    assert bus.writes[0][0] == "sync" and bus.writes[0][1] == ADDR["goal_position"][0]
    assert bus.writes[0][2] == {11: 2048, 12: 1000, 13: 3000, 14: 2048}       # 그리퍼(15) 제외
    torque_ids = [w[1] for w in bus.writes if w[0] == "write" and w[2] == ADDR["torque_enable"][0]]
    assert sorted(torque_ids) == [11, 12, 13, 14]
    d.write_positions({"joint1": math.pi / 2, "gripper": 1.0})
    assert bus.writes[-1][2] == {11: 3072}


# ---------------------------------------------------------------- 명령 루프
def _loop(drv, **sets):
    cfg = full_cfg(**sets)
    return MotorLoop(drv, SafetyLimiter(build_limits(cfg.robot)), cfg.robot)


def test_loop_follows_target_within_limits_and_watchdog_holds():
    drv = DryRunDriver(J, echo=False)
    loop = _loop(drv).start()
    try:
        for _ in range(60):
            loop.set_target({"joint1": math.radians(20)})
            time.sleep(0.01)
        assert loop.state == LoopState.RUNNING
        time.sleep(0.6)                                  # 목표 끊김 > command_timeout(0.3s)
        assert loop.state == LoopState.HOLD
        held = loop.cmd["joint1"]
        time.sleep(0.2)
        assert loop.cmd["joint1"] == pytest.approx(held, abs=math.radians(2))
    finally:
        loop.stop()
    ts = np.array([h[0] for h in drv.history])
    q = np.degrees([h[1]["joint1"] for h in drv.history])
    assert (np.abs(np.diff(q)) / np.maximum(np.diff(ts), 1e-3)).max() < 60 * 1.6   # 지터 고려
    assert 0 < q[-1] <= 20 + 1e-6


def test_loop_safe_stop_on_comm_failures_and_ignores_targets():
    drv = DryRunDriver(J, echo=False)
    loop = _loop(drv).start()
    try:
        def bad(_):
            raise CommError("x")
        drv.write_positions = bad
        loop.set_target({"joint1": 0.5})
        time.sleep(0.2)
        assert loop.state == LoopState.SAFE_STOP and "통신" in loop.safe_stop_reason
        before = dict(loop.cmd)
        loop.set_target({"joint1": 1.0})
        time.sleep(0.1)
        assert loop.cmd == before                        # SAFE_STOP 중엔 새 목표 무시
    finally:
        loop.stop()
    assert loop.state == LoopState.SAFE_STOP             # stop() 해도 SAFE_STOP 기록 유지


def test_safe_stop_hold_writes_measured_position():
    drv = DryRunDriver(J, initial={"joint1": 0.3}, echo=False)
    loop = _loop(drv).start()
    loop.safe_stop("비상 정지 키")
    loop.stop()
    assert drv.history[-1][1]["joint1"] == pytest.approx(0.3)
    assert drv.torque["joint1"] is False                 # hold 모드는 토크를 끄지 않음 (dry-run 은 원래 False)


def test_yaml_off_is_treated_as_release():
    drv = DryRunDriver(J, echo=False)
    drv.torque = {j: True for j in J}
    loop = _loop(drv, **{"robot.safe_stop.torque": "off"}).start()   # YAML: off → False
    loop.safe_stop("test")
    loop.stop()
    assert not any(drv.torque.values())


def test_safe_stop_torque_release_mode():
    drv = DryRunDriver(J, echo=False)
    drv.torque = {j: True for j in J}
    loop = _loop(drv, **{"robot.safe_stop.torque": "release"}).start()
    loop.safe_stop("test")
    loop.stop()
    assert not any(drv.torque.values())


def test_clear_safe_stop_restarts_from_measured():
    drv = DryRunDriver(J, echo=False)
    loop = _loop(drv).start()
    try:
        loop.safe_stop("test")
        drv.q["joint1"] = 0.2                            # 정지 중 사람이 팔을 움직였다고 가정
        loop.clear_safe_stop()
        assert loop.state == LoopState.HOLD and loop.cmd["joint1"] == pytest.approx(0.2)
    finally:
        loop.stop()


def test_loop_refuses_to_start_outside_limits():
    drv = DryRunDriver(J, initial={"joint1": math.radians(100)}, echo=False)    # 한계 ±90°
    loop = _loop(drv)
    with pytest.raises(OutOfLimits):
        loop.start()
    assert drv.history == []                                                    # 아무 명령도 안 나감


def _torque_tool():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("step4_robot", Path(__file__).parent.parent / "scripts/step4_robot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.torque_off


class TorqueBus(FakeBus):
    def __init__(self, on):
        super().__init__()
        self.on = set(on)

    def read(self, i, addr, size):
        if addr == ADDR["torque_enable"][0]:
            return int(i in self.on)
        return super().read(i, addr, size)

    def write(self, i, addr, size, value):
        super().write(i, addr, size, value)
        if addr == ADDR["torque_enable"][0]:
            (self.on.add if value else self.on.discard)(i)


def test_torque_off_only_after_confirm_and_includes_gripper():
    torque_off = _torque_tool()
    bus = TorqueBus(on={11, 12, 15})
    d = DynamixelDriver(load_config().robot, allow_motion=True, bus=bus)
    d.connect()
    assert torque_off(d, lambda: False) == [] and bus.writes == []          # 취소면 아무것도 안 씀
    assert torque_off(d, lambda: True) == ["joint1", "joint2", "gripper"]
    assert bus.on == set()
    assert all(w[2] == ADDR["torque_enable"][0] and w[3] == 0 for w in bus.writes)   # 토크 해제 외 쓰기 없음
