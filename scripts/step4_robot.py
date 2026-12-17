"""4단계: 다이나믹셀 드라이버 도구.

읽기 전용 (토크·목표 위치를 절대 쓰지 않음)
  monitor        관절각·전압·온도·토크 상태를 주기적으로 출력
  record-limits  토크가 꺼진 팔을 손으로 움직여 관절별 최소·최대 각을 기록 → config/robot_limits.yaml
  bus-latency    Sync Read 왕복 시간과 FTDI latency timer 측정

토크 해제 (관절 한계 설정 불필요, 확인 입력 필요)
  torque-off     켜진 토크를 끈다. 어깨·팔꿈치가 중력에 처지므로 팔을 받친 뒤 Enter 로 확인 (--yes 면 생략)

모터에 아무것도 보내지 않음
  dry-run        100Hz 명령 루프를 dry-run 드라이버로 돌려 명령·제한·워치독·SAFE_STOP 동작 확인

실제 구동 (모두 만족해야 실행: --enable-motion, robot.enable_motion=true, 관절 한계·속도·가속도 설정)
  move-test         한 관절을 현재 위치 ±amp 로 천천히 왕복 후 정지 (Ctrl+C = SAFE_STOP)
  set-position-mode 동작 모드를 3(위치 모드)으로 바꾸고 펌웨어 위치 한계를 관절 한계로 기록 (EEPROM, --yes 필요)

예)
  python scripts/step4_robot.py monitor
  python scripts/step4_robot.py record-limits
  python scripts/step4_robot.py dry-run --from-robot --inject-fault
  python scripts/step4_robot.py move-test --config config/robot_limits.yaml --set robot.enable_motion=true \
      --enable-motion --joint joint1 --amp-deg 5
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robocam.config import ROOT, load_config  # noqa: E402
from robocam.latency import LatencyRecorder, percentile_stats  # noqa: E402
from robocam.robot.driver import DryRunDriver, DynamixelDriver  # noqa: E402
from robocam.robot.loop import LoopState, MotorLoop  # noqa: E402
from robocam.robot.safety import (SafetyLimiter, build_limits, motion_blockers, out_of_limits,  # noqa: E402
                                  workspace_cfg)
from robocam.robot.units import ADDR, STATE_BLOCK, rad_to_tick  # noqa: E402
from robocam.types import now  # noqa: E402

log = logging.getLogger("step4")


def fmt_q(q: dict, ticks: dict | None = None) -> str:
    return "  ".join(f"{j}={math.degrees(v):+8.2f}°" + (f"({ticks[j]})" if ticks else "") for j, v in q.items())


def connect_readonly(cfg) -> DynamixelDriver:
    d = DynamixelDriver(cfg.robot, allow_motion=False)
    d.connect()
    return d


# ---------------------------------------------------------------- 읽기 전용
def cmd_monitor(cfg, args) -> int:
    d = connect_readonly(cfg)
    try:
        print("토크:", d.torque_status())
        print("상태:", json.dumps(d.read_health(), ensure_ascii=False))
        t_end = now() + args.duration if args.duration else float("inf")
        while now() < t_end:
            st = d.read_state()
            print(fmt_q(st.position, st.ticks))
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        pass
    finally:
        d.close()
    return 0


def cmd_record_limits(cfg, args) -> int:
    d = connect_readonly(cfg)
    joints = list(cfg.robot.control_joints)
    try:
        torque = d.torque_status()
        on = [j for j in joints if torque.get(j)]
        if on:
            print(f"토크가 켜진 관절 {on}: 손으로 움직일 수 없습니다. 토크를 끈 뒤 다시 실행하세요.")
            return 1
        print("팔을 손으로 천천히 움직여, 각 관절이 안전하게 갈 수 있는 끝까지 한 번씩 가져가 주세요.")
        print("카메라 케이블이 당기거나 팔이 책상·몸체에 닿기 직전이 끝입니다. 끝나면 Ctrl+C.")
        lo = {j: math.inf for j in joints}
        hi = {j: -math.inf for j in joints}
        while True:
            st = d.read_state()
            for j in joints:
                lo[j] = min(lo[j], st.position[j])
                hi[j] = max(hi[j], st.position[j])
            line = "  ".join(f"{j} [{math.degrees(lo[j]):+7.1f},{math.degrees(hi[j]):+7.1f}] now "
                             f"{math.degrees(st.position[j]):+7.1f}" for j in joints)
            print("\r" + line, end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        d.close()
    m = args.margin_deg
    limits = {}
    for j in joints:
        a, b = math.degrees(lo[j]) + m, math.degrees(hi[j]) - m
        if not (b - a > 2):
            print(f"{j}: 움직인 범위가 여유 {m}° 를 빼면 너무 좁음 ({math.degrees(lo[j]):.1f}~{math.degrees(hi[j]):.1f}). 저장 안 함")
            return 1
        limits[j] = [round(a, 1), round(b, 1)]
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    doc = {"robot": {
        "joint_limits_deg": limits,
        # 보수적 시작값. 5단계 튜닝 때 올린다. 어깨·팔꿈치(joint2,3)는 무거운 쪽이라 더 낮게
        "max_velocity_dps": {"joint1": 60, "joint2": 30, "joint3": 30, "joint4": 60},
        "max_accel_dps2": {"joint1": 240, "joint2": 120, "joint3": 120, "joint4": 240},
    }}
    out.write_text("# record-limits 로 측정 (여유 %.1f°). 실제 구동은 여전히 robot.enable_motion=true 와 "
                   "--enable-motion 이 필요하다.\n" % m + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    print(f"저장: {out}")
    print(yaml.safe_dump(doc, sort_keys=False))
    return 0


def cmd_bus_latency(cfg, args) -> int:
    d = connect_readonly(cfg)
    lt = Path("/sys/bus/usb-serial/devices") / Path(cfg.robot.port).name / "latency_timer"
    timer = lt.read_text().strip() if lt.exists() else "알 수 없음"
    try:
        rt = []
        addr, size = STATE_BLOCK
        for _ in range(args.n):
            t0 = now()
            d.bus.sync_read(addr, size, d.read_ids)
            rt.append(now() - t0)
        s = percentile_stats(np.array(rt) * 1000)
    finally:
        d.close()
    print(f"FTDI latency_timer: {timer} ms")
    print(f"Sync Read ({len(d.read_ids)}개 × {size} bytes) 왕복 ms: " +
          ", ".join(f"{k} {v:.2f}" for k, v in s.items() if k != "count"))
    # Sync Write 는 응답이 없으므로 송신 시간 = 패킷 길이 / 보레이트로 추정
    n_bytes = 14 + len(cfg.robot.control_joints) * (1 + 4)
    print(f"Sync Write(Goal Position, {len(cfg.robot.control_joints)}개) 송신 추정: "
          f"{n_bytes * 10 / cfg.robot.baudrate * 1000:.2f} ms ({n_bytes} bytes @ {cfg.robot.baudrate} bps)")
    if timer not in ("1", "알 수 없음"):
        print("권장: latency timer 를 1 ms 로 낮추면 Sync Read 가 빨라집니다 (sudo 필요, README 참고)")
    return 0


# ---------------------------------------------------------------- dry-run
def cmd_dry_run(cfg, args) -> int:
    joints = list(cfg.robot.control_joints)
    initial = None
    if args.from_robot:
        d = connect_readonly(cfg)
        initial = d.read_state().position
        d.close()
        print("실제 로봇 현재 자세에서 시작:", fmt_q({j: initial[j] for j in joints}))
    blockers = motion_blockers(cfg.robot)
    if blockers:
        print("참고: 실제 구동은 아직 막혀 있음 →", "; ".join(blockers))
    drv = DryRunDriver(joints, initial, cfg.robot.dry_run.log_every_n)
    lat = LatencyRecorder(keep_all=True)
    lim = SafetyLimiter(build_limits(cfg.robot, allow_missing=True), workspace_cfg(cfg.robot))
    loop = MotorLoop(drv, lim, cfg.robot, lat).start()
    base = dict(loop.cmd)
    t0 = now()
    gap_done = fault_done = False
    try:
        while now() - t0 < args.duration:
            t = now() - t0
            # 3~3.6초: 목표 송신을 멈춰 워치독(HOLD) 확인
            if 3.0 <= t < 3.6:
                time.sleep(0.01)
                gap_done = True
                continue
            tgt = dict(base)
            for j, a in ((args.joint, args.amp_deg), ("joint4", args.amp_deg / 2)):
                if j in tgt:
                    tgt[j] = base[j] + math.radians(a) * math.sin(2 * math.pi * args.freq * t)
            if args.step_at and abs(t - args.step_at) < 0.02:
                tgt[args.joint] = base[args.joint] + math.radians(90)     # 한계·속도 제한 확인용 큰 계단
            loop.set_target(tgt)
            if args.inject_fault and t > args.duration - 1.5 and not fault_done:
                print("통신 장애 주입 → SAFE_STOP 기대")
                drv.write_positions = _failing_writer()
                fault_done = True
            time.sleep(1 / 30)               # 비전 루프 30Hz 흉내
    except KeyboardInterrupt:
        loop.safe_stop("사용자 Ctrl+C")
    loop.stop()
    s = lat.summary()
    iv = s.get("motor.interval", {})
    print(f"\n명령 루프: {len(drv.history)} 회 송신, 주기 p50 {iv.get('p50', 0):.2f} ms p95 {iv.get('p95', 0):.2f} "
          f"p99 {iv.get('p99', 0):.2f} max {iv.get('max', 0):.2f} ms")
    print(f"제한기: 목표 클램프 {lim.clamp_events} 회, 작업공간 거부 {lim.workspace_rejects} 회")
    print(f"워치독 구간 지남: {gap_done}, 최종 상태: {loop.state.value} {loop.safe_stop_reason}")
    hist = np.array([[h[1][args.joint] for h in drv.history]])
    if hist.size > 2:
        ts = np.array([h[0] for h in drv.history])
        v = np.diff(hist[0]) / np.maximum(np.diff(ts), 1e-4)
        print(f"{args.joint} 명령 최대 속도 {np.degrees(np.abs(v)).max():.1f} deg/s "
              f"(한계 {math.degrees(lim.limits[args.joint].vmax):.0f})")
    out = ROOT / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_step4_dryrun.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        f.write("t," + ",".join(joints) + "\n")
        for t, q in drv.history:
            f.write(f"{t:.5f}," + ",".join(f"{q[j]:.6f}" for j in joints) + "\n")
    print(f"명령 기록: {out}")
    return 0


def _failing_writer():
    from robocam.robot.driver import CommError

    def w(_q):
        raise CommError("주입된 장애")
    return w


# ---------------------------------------------------------------- 실제 구동
def require_motion(cfg, args) -> bool:
    blockers = motion_blockers(cfg.robot)
    if not args.enable_motion:
        blockers.insert(0, "--enable-motion 옵션 없음")
    if blockers:
        print("실제 구동 거부:\n  - " + "\n  - ".join(blockers))
        return False
    return True


def cmd_move_test(cfg, args) -> int:
    if not require_motion(cfg, args):
        return 2
    lat = LatencyRecorder(keep_all=True)
    d = DynamixelDriver(cfg.robot, allow_motion=True)
    d.connect()
    lim = SafetyLimiter(build_limits(cfg.robot), workspace_cfg(cfg.robot))
    loop = None
    bad = out_of_limits(d.read_state().position, lim.limits)
    if bad:
        print("현재 자세가 관절 한계 밖입니다. 토크를 켜지 않고 종료합니다.\n  - " + "\n  - ".join(bad))
        print("팔을 손으로 한계 안으로 옮기거나, record-limits 를 다시 해 주세요.")
        d.close()
        return 2
    try:
        d.set_profile(cfg.robot.profile.velocity, cfg.robot.profile.acceleration)
        if cfg.robot.gripper.hold_tick is not None:
            log.info("그리퍼는 이 테스트에서 건드리지 않음")
        d.set_torque(True)
        loop = MotorLoop(d, lim, cfg.robot, lat).start()
        base = dict(loop.cmd)
        print("시작 자세:", fmt_q(base))
        t0 = now()
        while now() - t0 < args.duration:
            t = now() - t0
            tgt = dict(base)
            tgt[args.joint] = base[args.joint] + math.radians(args.amp_deg) * math.sin(2 * math.pi * args.freq * t)
            loop.set_target(tgt)
            if loop.state == LoopState.SAFE_STOP:
                break
            time.sleep(1 / 30)
        t1 = now()
        while now() - t1 < 2.0 and loop.state != LoopState.SAFE_STOP:   # 복귀하는 동안 목표를 계속 보낸다
            loop.set_target(base)
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        if loop:
            loop.safe_stop("사용자 Ctrl+C")
    finally:
        if loop:
            loop.stop()
            err = loop.tracking_error()
            print("최종 추종 오차(명령-측정):", {j: f"{math.degrees(v):+.2f}°" for j, v in err.items()})
        print(lat.format())
        print("토크는 켜진 상태로 유지합니다(중력 처짐 방지). 끄려면 팔을 받친 뒤 torque-off 를 실행하세요.")
        d.close()
    return 0


def torque_off(d: DynamixelDriver, confirm) -> list[str]:
    """켜진 관절만 토크를 끈다. confirm() 이 False 면 아무것도 쓰지 않는다. 끈 관절 목록을 돌려준다."""
    on = [n for n, v in d.torque_status().items() if v]
    if not on:
        print("토크가 켜진 모터가 없습니다.")
        return []
    print("토크가 켜진 관절:", ", ".join(on))
    if not confirm():
        print("취소했습니다. 아무것도 쓰지 않았습니다.")
        return []
    d.set_torque(False, on)
    left = [n for n, v in d.torque_status().items() if v]
    if left:
        print("토크가 아직 켜져 있음:", ", ".join(left))
    else:
        print("모든 모터 토크 OFF")
    return on


def cmd_torque_off(cfg, args) -> int:
    # 토크를 끄는 것은 위치 명령이 아니므로 관절 한계는 요구하지 않는다. 대신 사람 확인을 받는다.
    d = DynamixelDriver(cfg.robot, allow_motion=True)
    d.connect()

    def confirm() -> bool:
        if args.yes:
            return True
        print("토크를 끄면 어깨·팔꿈치가 중력에 처집니다. 팔을 손으로 받친 뒤 Enter (취소: n 또는 Ctrl+C)")
        try:
            return input().strip().lower() not in ("n", "no")
        except (KeyboardInterrupt, EOFError):
            return False
    try:
        torque_off(d, confirm)
    finally:
        d.close()
    return 0


def cmd_set_position_mode(cfg, args) -> int:
    if not require_motion(cfg, args):
        return 2
    if not args.yes:
        print("EEPROM 을 바꾸는 작업입니다. --yes 를 붙여야 실행합니다.")
        return 2
    d = DynamixelDriver(cfg.robot, allow_motion=True)
    d.connect()
    try:
        if any(d.torque_status()[j] for j in cfg.robot.control_joints):
            print("토크가 켜져 있으면 EEPROM 을 쓸 수 없습니다. 팔을 받치고 토크를 끈 뒤 다시 실행하세요.")
            return 1
        for j in cfg.robot.control_joints:
            i = d.ids[j]
            lo, hi = cfg.robot.joint_limits_deg[j]
            d.bus.write(i, *ADDR["operating_mode"], 3)
            d.bus.write(i, *ADDR["min_position_limit"], rad_to_tick(math.radians(lo)))
            d.bus.write(i, *ADDR["max_position_limit"], rad_to_tick(math.radians(hi)))
            print(f"{j}(id {i}): 모드 3, 위치 한계 [{lo}, {hi}]°")
    finally:
        d.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["monitor", "record-limits", "bus-latency", "dry-run", "move-test",
                                        "set-position-mode", "torque-off"])
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--enable-motion", action="store_true", help="실제 구동 허용 (설정 조건도 모두 만족해야 함)")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--hz", type=float, default=5)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--margin-deg", type=float, default=5.0)
    ap.add_argument("--out", default="config/robot_limits.yaml")
    ap.add_argument("--from-robot", action="store_true")
    ap.add_argument("--inject-fault", action="store_true")
    ap.add_argument("--joint", default="joint1")
    ap.add_argument("--amp-deg", type=float, default=10.0)
    ap.add_argument("--freq", type=float, default=0.3)
    ap.add_argument("--step-at", type=float, default=0.0)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s")
    cfg = load_config(args.config, args.set)
    if args.command == "dry-run" and not args.duration:
        args.duration = 8.0
    if args.command == "move-test" and not args.duration:
        args.duration = 6.0
    if args.command == "move-test" and args.amp_deg > 10:
        print("move-test 진폭은 10° 이하로 제한합니다")
        args.amp_deg = 10.0
    return {"monitor": cmd_monitor, "record-limits": cmd_record_limits, "bus-latency": cmd_bus_latency,
            "dry-run": cmd_dry_run, "move-test": cmd_move_test,
            "set-position-mode": cmd_set_position_mode, "torque-off": cmd_torque_off}[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
