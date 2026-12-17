"""6단계: 작업 자세와 카메라 보정.

읽기 전용
  save-ready   현재 자세를 작업 자세로 저장 → config/robot_ready.yaml (토크 끈 팔을 손으로 맞춘 뒤 실행)
  show         저장된 작업 자세·보정값과 현재 자세 비교

실제 구동 (--enable-motion, robot.enable_motion=true, 관절 한계 설정이 모두 필요)
  verify-pitch joint2·joint3 를 각각 조금 움직여 화면 이동을 joint4 와 비교 → 세 관절의 피치 방향이 같은지 확인.
               같으면 config/pitch_verify.yaml 에 기록하고, 그때부터 7단계 높이 보조(joint2·3)가 동작
  go-pose      --pose 로 지정한 자세로 천천히 이동 (모든 관절 동시 도착, 관절 공간 직선 경로). --save-ready
  teach-ready  토크를 끄고 팔을 손으로 원하는 자세에 둔 뒤 Enter → 그 자리에서 토크를 다시 켜 고정하고
               작업 자세로 저장 (손을 놓아도 처지지 않음). 저장 후 calibrate 를 다시 실행할 것
  go-ready     작업 자세로 이동. 현재 자세가 한계 밖(예: 접힌 휴식 자세)이면 거부하고,
               --allow-outside-start 를 붙이면 '안쪽 방향만 + 속도 0.3배' 복귀 모드로 이동
  calibrate    joint1(팬)·joint4(틸트)를 ±delta 만큼 돌려 화면 이동량을 재고
               화각(초점거리), 방향 부호, 카메라 롤을 계산 → config/camera_calib.yaml

예)
  python scripts/step6_calibrate.py calibrate --enable-motion --set robot.enable_motion=true
  python scripts/step6_calibrate.py go-ready --enable-motion --set robot.enable_motion=true
(config/robot_limits.yaml, robot_ready.yaml, camera_calib.yaml, face.yaml 은 있으면 자동으로 읽는다)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robocam.calib.visual import AxisMeasure, compute_calib, estimate_shift  # noqa: E402
from robocam.capture import make_source  # noqa: E402
from robocam.config import ROOT, load_config  # noqa: E402
from robocam.latency import LatencyRecorder  # noqa: E402
from robocam.robot.driver import DynamixelDriver  # noqa: E402
from robocam.robot.kinematics import camera_pitch  # noqa: E402
from robocam.robot.loop import LoopState, MotorLoop  # noqa: E402
from robocam.robot.safety import SafetyLimiter, build_limits, motion_blockers, out_of_limits, workspace_cfg  # noqa: E402
from robocam.types import now  # noqa: E402

log = logging.getLogger("step6")
AUTO_CONFIGS = ["config/face.yaml", "config/robot_limits.yaml", "config/robot_ready.yaml", "config/camera_calib.yaml",
                "config/pitch_verify.yaml"]


def deg(q: dict) -> dict:
    return {j: round(math.degrees(v), 2) for j, v in q.items()}


def require_motion(cfg, args) -> bool:
    b = motion_blockers(cfg.robot)
    if not args.enable_motion:
        b.insert(0, "--enable-motion 옵션 없음")
    if b:
        print("실제 구동 거부:\n  - " + "\n  - ".join(b))
        return False
    return True


def ready_target(cfg) -> dict | None:
    r = cfg.robot.get("ready_pose_deg")
    if not r:
        return None
    return {j: math.radians(float(r[j])) for j in cfg.robot.control_joints}


def start_motion(cfg, recover: bool = False):
    d = DynamixelDriver(cfg.robot, allow_motion=True)
    d.connect()
    lim = SafetyLimiter(build_limits(cfg.robot), workspace_cfg(cfg.robot), recover=recover,
                        recover_scale=float(cfg.robot.recover_speed_scale))
    d.set_profile(cfg.robot.profile.velocity, cfg.robot.profile.acceleration)
    d.set_torque(True)
    loop = MotorLoop(d, lim, cfg.robot, LatencyRecorder()).start()
    return d, loop


def write_yaml(rel: str, doc: dict, comment: str) -> Path:
    p = ROOT / rel
    p.write_text(f"# {comment}\n" + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    return p


# ---------------------------------------------------------------- 읽기 전용
def cmd_save_ready(cfg, args) -> int:
    d = DynamixelDriver(cfg.robot)
    d.connect()
    st = d.read_state()
    d.close()
    q = {j: st.position[j] for j in cfg.robot.control_joints}
    bad = out_of_limits(q, build_limits(cfg.robot))
    if bad:
        print("현재 자세가 관절 한계 밖이라 작업 자세로 저장할 수 없습니다:\n  - " + "\n  - ".join(bad))
        return 1
    pose = {j: round(math.degrees(v), 1) for j, v in q.items()}
    p = write_yaml("config/robot_ready.yaml", {"robot": {"ready_pose_deg": pose}},
                   f"save-ready 로 저장. 카메라 피치 {math.degrees(camera_pitch(q)):+.1f}° (부호 미검증)")
    print(f"작업 자세 저장: {pose}\n→ {p}")
    return 0


def teach_ready(d: DynamixelDriver, joints: list, limits, wait_enter, show=print) -> dict | None:
    """토크 끔 → 사용자가 자세를 잡고 Enter → 한계 안이면 토크 켜서 고정하고 그 자세를 돌려준다.
    wait_enter(): 0.1초 안에 Enter 가 눌렸으면 True, 취소면 None. 한계 밖에서 Enter 면 저장하지 않고 계속 기다린다."""
    d.set_torque(False, joints)
    while True:
        st = d.read_state()
        q = {j: st.position[j] for j in joints}
        bad = out_of_limits(q, limits)
        show("\r" + "  ".join(f"{j}={math.degrees(v):+7.1f}" for j, v in q.items()) +
             ("   [한계 밖: " + ", ".join(b.split(" ")[0] for b in bad) + "]" if bad else "   [OK]") + " " * 10)
        k = wait_enter()
        if k is None:
            return None
        if k:
            if bad:
                show("\n한계 밖이라 저장할 수 없습니다. 자세를 고친 뒤 다시 Enter\n")
                continue
            d.set_torque(True, joints)          # 목표 = 현재 위치로 맞춘 뒤 켜므로 튀지 않음
            return q


def cmd_teach_ready(cfg, args) -> int:
    if not require_motion(cfg, args):
        return 2
    import select
    joints = list(cfg.robot.control_joints)
    lims = build_limits(cfg.robot)
    d = DynamixelDriver(cfg.robot, allow_motion=True)
    d.connect()
    print("토크를 끄면 어깨·팔꿈치가 처집니다. 팔을 손으로 받친 뒤 Enter (취소: Ctrl+C)")
    try:
        input()
    except (KeyboardInterrupt, EOFError):
        d.close()
        print("취소")
        return 1

    def wait_enter():
        r, _, _ = select.select([sys.stdin], [], [], 0.1)
        if r:
            sys.stdin.readline()
            return True
        return False
    print("토크 OFF. 팔을 원하는 작업 자세로 옮기고, 한 손으로 받친 채 Enter → 그 자리에서 고정·저장")
    try:
        q = teach_ready(d, joints, lims, wait_enter, show=lambda x: print(x, end="", flush=True))
    except KeyboardInterrupt:
        q = None
        print("\n취소: 토크가 꺼져 있습니다. 팔을 내려놓거나 go-ready 로 복귀하세요.")
    finally:
        d.close()
    if q is None:
        return 1
    pose = {j: round(math.degrees(v), 1) for j, v in q.items()}
    p = write_yaml("config/robot_ready.yaml", {"robot": {"ready_pose_deg": pose}},
                   f"teach-ready 로 저장. 카메라 피치 {math.degrees(camera_pitch(q)):+.1f}° (부호 미검증)")
    print(f"\n토크 ON (자세 고정). 작업 자세 저장: {pose}\n→ {p}")
    print("작업 자세가 바뀌었으니 calibrate 를 다시 실행하세요.")
    return 0


def judge_pitch(dy: dict[str, float], deltas: dict[str, float], tol: float = 0.35) -> tuple[bool, dict]:
    """각 관절 1° 당 화면 세로 이동을 joint4 와 비교. 비율이 +1 근처(1±tol)면 같은 피치 방향.
    (작은 손목 평행 이동에 의한 시차는 몇 m 떨어진 배경에서 무시할 만함)"""
    per = {j: dy[j] / deltas[j] for j in dy}
    ratio = {j: per[j] / per["joint4"] for j in per if j != "joint4"}
    ok = abs(per["joint4"]) > 10 and all(abs(r - 1) < tol for r in ratio.values())
    return ok, ratio


def cmd_verify_pitch(cfg, args) -> int:
    if not require_motion(cfg, args):
        return 2
    lims = build_limits(cfg.robot)
    dlt = math.radians(args.delta_deg)
    js = ["joint4", "joint2", "joint3"]
    d0 = DynamixelDriver(cfg.robot)
    d0.connect()
    cur = d0.read_state().position
    d0.close()
    bad = out_of_limits(cur, lims)
    if bad:
        print("현재 자세가 한계 밖이라 거부합니다:", bad)
        return 2
    for j in js:
        if not (lims[j].lo + dlt <= cur[j] <= lims[j].hi - dlt):
            print(f"{j} 가 한계에 너무 가까워 ±{args.delta_deg}° 를 움직일 수 없습니다")
            return 2
    src = make_source(cfg)
    src.start()
    d = loop = None
    dy, deltas = {}, {}
    try:
        _, last = grab(src, 1, -1, float(cfg.camera.get("warmup_s", 1.5)))
        d, loop = start_motion(cfg)
        base = dict(loop.cmd)
        others = {"joint2": 2.0, "joint3": 2.5, "joint4": 1.5}      # 중력 처짐 허용
        for j in js:
            vals = []
            for sgn in (+1, -1):
                if not loop.wait_settled(base, timeout=6, joints=[j], tol_deg=args.tol_deg + 0.4,
                                         other_tol_deg=max(v for k, v in others.items() if k != j)):
                    raise RuntimeError(f"기준 자세 복귀 실패 ({loop.state.value}) 오차 {deg(loop.tracking_error())}")
                ref, last = grab(src, 2, last, args.settle_s, lambda: loop.set_target(base))
                q_ref = dict(loop.measured.position)
                tgt = dict(base)
                tgt[j] = base[j] + sgn * dlt
                if not loop.wait_settled(tgt, timeout=6, joints=[j], tol_deg=args.tol_deg + 0.4,
                                         other_tol_deg=max(v for k, v in others.items() if k != j)):
                    raise RuntimeError(f"{j} 이동 실패 ({loop.state.value}) 오차 {deg(loop.tracking_error())}")
                img, last = grab(src, 2, last, args.settle_s, lambda: loop.set_target(tgt))
                q = loop.measured.position
                sh = estimate_shift(ref, img)
                # 실제 피치 변화 = 이 관절 변화 + 다른 피치 관절의 처짐 변화
                act = sum(q[k] - q_ref[k] for k in js)
                print(f"  {j} {sgn * args.delta_deg:+.0f}° (피치 관절 합 {math.degrees(act):+.2f}°): "
                      f"dy {sh.dy:+7.1f}px dx {sh.dx:+6.1f}px (inlier {sh.inliers}/{sh.n_points})")
                if not sh.ok:
                    raise RuntimeError(f"{j}: 화면 이동 측정 신뢰 낮음 — 무늬가 있는 쪽을 보게 하고 다시")
                vals.append((sh.dy, math.degrees(act)))
            dy[j] = vals[0][0] - vals[1][0]
            deltas[j] = vals[0][1] - vals[1][1]
        loop.wait_settled(base, timeout=6, joints=js, tol_deg=1.0)
    except KeyboardInterrupt:
        if loop:
            loop.safe_stop("사용자 Ctrl+C")
        return 1
    except Exception as e:  # noqa: BLE001
        log.error("검증 중단: %s", e)
        if loop:
            loop.safe_stop(f"검증 오류: {e}")
        return 1
    finally:
        if loop:
            loop.stop()
        if d:
            d.close()
        src.stop()
    ok, ratio = judge_pitch(dy, deltas)
    print("joint4 대비 1° 당 화면 이동 비율:", {j: round(r, 2) for j, r in ratio.items()}, "(같은 방향이면 약 +1)")
    if not ok:
        print("피치 방향이 기구학 가정과 다릅니다 → 높이 보조를 켜지 않습니다.")
        return 1
    p = write_yaml("config/pitch_verify.yaml", {"servo": {"pitch_joints_verified": True}},
                   f"verify-pitch {time.strftime('%Y-%m-%d %H:%M')}: joint4 대비 비율 "
                   + ", ".join(f"{j} {r:.2f}" for j, r in ratio.items()))
    print("확인됨: joint2·3·4 가 같은 피치 방향 → 높이 보조 사용 가능\n저장:", p)
    return 0


def cmd_show(cfg, args) -> int:
    d = DynamixelDriver(cfg.robot)
    d.connect()
    st = d.read_state()
    torque = d.torque_status()
    d.close()
    print("현재 자세:", deg({j: st.position[j] for j in cfg.robot.control_joints}), "토크:", torque)
    print("작업 자세:", cfg.robot.get("ready_pose_deg"))
    print("보정값: hfov", cfg.camera.get("hfov_deg"), "servo", dict(cfg.servo))
    print("한계 밖:", out_of_limits(st.position, build_limits(cfg.robot)) or "없음")
    return 0


# ---------------------------------------------------------------- 구동
def parse_pose(text: str) -> dict:
    """'joint2=-30,joint3=20' → {'joint2': rad, ...}"""
    out = {}
    for part in text.split(","):
        k, v = part.split("=")
        out[k.strip()] = math.radians(float(v))
    return out


def coordinated_vmax(cur: dict, tgt: dict, top_dps: float, vmax: dict) -> dict:
    """모든 관절이 동시에 도착하도록 관절별 속도 상한 (rad/s). 가장 많이 움직이는 관절이 top_dps.
    관절 공간 직선 경로라 중간 자세를 미리 계산해 확인할 수 있다."""
    d = {j: abs(tgt[j] - cur[j]) for j in tgt}
    m = max(d.values()) or 1.0
    return {j: max(min(vmax[j], math.radians(top_dps) * d[j] / m), math.radians(0.5)) for j in tgt}


def cmd_go_pose(cfg, args) -> int:
    """지정 자세로 천천히(모든 관절 동시 도착) 이동. --save-ready 면 도착 후 작업 자세로 저장."""
    if not require_motion(cfg, args):
        return 2
    if not args.pose:
        print("--pose joint2=-30,joint3=20,joint4=13 처럼 지정하세요 (빠진 관절은 현재 값 유지)")
        return 1
    lims = build_limits(cfg.robot)
    d0 = DynamixelDriver(cfg.robot)
    d0.connect()
    cur = {j: d0.read_state().position[j] for j in cfg.robot.control_joints}
    d0.close()
    tgt = dict(cur)
    tgt.update(parse_pose(args.pose))
    bad = out_of_limits(tgt, lims, tol_deg=0.0) + out_of_limits(cur, lims)
    if bad:
        print("현재 또는 목표 자세가 관절 한계 밖이라 거부합니다:", bad)
        return 2
    print("현재:", deg(cur), "\n목표:", deg(tgt))
    d = DynamixelDriver(cfg.robot, allow_motion=True)
    d.connect()
    vm = coordinated_vmax(cur, tgt, args.top_dps, {j: lims[j].vmax for j in tgt})
    for j in tgt:
        lims[j].vmax = vm[j]
    lim = SafetyLimiter(lims, workspace_cfg(cfg.robot))
    d.set_profile(cfg.robot.profile.velocity, cfg.robot.profile.acceleration)
    d.set_torque(True)
    loop = MotorLoop(d, lim, cfg.robot, LatencyRecorder()).start()
    ok = False
    try:
        ok = loop.wait_settled(tgt, tol_deg=args.tol_deg, timeout=args.timeout, joints=["joint1", "joint4"],
                               other_tol_deg=2.5)
        print("도착" if ok else f"시간 초과 또는 정지 ({loop.state.value} {loop.safe_stop_reason})")
        print("최종 오차:", {j: f"{math.degrees(v):+.2f}°" for j, v in loop.tracking_error().items()})
    except KeyboardInterrupt:
        loop.safe_stop("사용자 Ctrl+C")
    finally:
        loop.stop()
        d.close()
    if ok and args.save_ready:
        pose = {j: round(math.degrees(v), 1) for j, v in tgt.items()}
        p = write_yaml("config/robot_ready.yaml", {"robot": {"ready_pose_deg": pose}},
                       f"go-pose 로 이동 후 저장. 카메라 피치 {math.degrees(camera_pitch(tgt)):+.1f}° (부호 확인됨)")
        print("작업 자세 저장 (명령 자세 기준, 중력 처짐 제외):", pose, "→", p)
    return 0 if ok else 1


def cmd_go_ready(cfg, args) -> int:
    if not require_motion(cfg, args):
        return 2
    tgt = ready_target(cfg)
    if tgt is None:
        print("작업 자세가 없습니다. 팔을 손으로 맞춘 뒤 save-ready 를 먼저 실행하세요.")
        return 1
    lims = build_limits(cfg.robot)
    if out_of_limits(tgt, lims, tol_deg=0.0):
        print("작업 자세가 관절 한계 밖입니다:", out_of_limits(tgt, lims, tol_deg=0.0))
        return 1
    d0 = DynamixelDriver(cfg.robot)
    d0.connect()
    cur = d0.read_state().position
    d0.close()
    bad = out_of_limits(cur, lims)
    if bad and not args.allow_outside_start:
        print("현재 자세가 한계 밖이라 거부합니다 (토크 안 켬):\n  - " + "\n  - ".join(bad))
        print("한계 밖에서 안쪽 방향으로만 천천히 복귀하려면 --allow-outside-start 를 붙이세요.")
        return 2
    print("현재:", deg({j: cur[j] for j in tgt}), "→ 목표:", deg(tgt))
    d, loop = start_motion(cfg, recover=bool(bad))
    try:
        # 어깨·팔꿈치는 중력 때문에 정지 오차가 1~1.5° 남는다 (실측, 위치 P 제어만 쓰는 기본 게인)
        ok = loop.wait_settled(tgt, tol_deg=args.tol_deg, timeout=args.timeout, joints=["joint1", "joint4"],
                               other_tol_deg=2.0)
        print("도착" if ok else f"시간 초과 또는 정지 ({loop.state.value} {loop.safe_stop_reason})")
        print("최종 오차:", {j: f"{math.degrees(v):+.2f}°" for j, v in loop.tracking_error().items()})
    except KeyboardInterrupt:
        loop.safe_stop("사용자 Ctrl+C")
    finally:
        loop.stop()
        d.close()
    return 0


def grab(src, n: int, after_id: int, settle_s: float, keepalive=None) -> tuple[np.ndarray, int]:
    """settle_s 이후에 찍힌 프레임 n 장 중 마지막 장 (노출·지연 여유).
    keepalive: 프레임마다 호출 (모터 루프 워치독이 정지 유지로 바뀌지 않게 목표를 계속 보냄)."""
    t0 = now()
    last = after_id
    img = None
    got = 0
    while got < n:
        f = src.read(after_id=last, timeout=2.0)
        if f is None:
            raise RuntimeError("카메라 프레임 없음")
        last = f.frame_id
        if keepalive:
            keepalive()
        if f.t_read_start >= t0 + settle_s or f.t_capture >= t0 + settle_s:
            img = f.image
            got += 1
    return img, last


def cmd_calibrate(cfg, args) -> int:
    if not require_motion(cfg, args):
        return 2
    lims = build_limits(cfg.robot)
    dlt = math.radians(args.delta_deg)
    d0 = DynamixelDriver(cfg.robot)
    d0.connect()
    cur = d0.read_state().position
    d0.close()
    bad = out_of_limits(cur, lims)
    if bad:
        print("현재 자세가 한계 밖이라 거부합니다:", bad)
        return 2
    for j in ("joint1", "joint4"):
        if not (lims[j].lo + dlt <= cur[j] <= lims[j].hi - dlt):
            print(f"{j} 가 한계에 너무 가까워 ±{args.delta_deg}° 를 움직일 수 없습니다")
            return 2
    src = make_source(cfg)
    src.start()
    out_dir = ROOT / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_step6_calib"
    out_dir.mkdir(parents=True, exist_ok=True)
    d = loop = None
    meas: dict[str, list[AxisMeasure]] = {"joint1": [], "joint4": []}
    repeat = []
    try:
        _, last = grab(src, 1, -1, float(cfg.camera.get("warmup_s", 1.5)))
        d, loop = start_motion(cfg)
        base = dict(loop.cmd)
        pitch = math.degrees(camera_pitch(base))
        print(f"기준 자세 {deg(base)}  카메라 피치 {pitch:+.1f}° (부호 미검증)")
        for j in ("joint1", "joint4"):
            for sgn in (+1, -1):
                if not loop.wait_settled(base, timeout=5, joints=[j], tol_deg=args.tol_deg):
                    raise RuntimeError(f"기준 자세 복귀 실패 ({loop.state.value}) 오차 {deg(loop.tracking_error())}")
                ref, last = grab(src, 2, last, args.settle_s, lambda: loop.set_target(base))
                q_ref = dict(loop.measured.position)
                tgt = dict(base)
                tgt[j] = base[j] + sgn * dlt
                if not loop.wait_settled(tgt, timeout=5, joints=[j], tol_deg=args.tol_deg):
                    raise RuntimeError(f"{j} 이동 실패 ({loop.state.value}) 오차 {deg(loop.tracking_error())}")
                img, last = grab(src, 2, last, args.settle_s, lambda: loop.set_target(tgt))
                q = loop.measured.position
                actual = math.degrees(q[j] - q_ref[j])
                sh = estimate_shift(ref, img)
                meas[j].append(AxisMeasure(j, actual, sh))
                cv2.imwrite(str(out_dir / f"{j}_{'p' if sgn > 0 else 'm'}_ref.jpg"), cv2.resize(ref, (960, 540)))
                cv2.imwrite(str(out_dir / f"{j}_{'p' if sgn > 0 else 'm'}_moved.jpg"), cv2.resize(img, (960, 540)))
                print(f"  {j} {actual:+.2f}°: 화면 이동 dx {sh.dx:+7.1f}px dy {sh.dy:+7.1f}px 회전 {sh.rot_deg:+.2f}° "
                      f"(inlier {sh.inliers}/{sh.n_points})")
        loop.wait_settled(base, timeout=5, joints=["joint1", "joint4"])
        end, last = grab(src, 2, last, args.settle_s, lambda: loop.set_target(base))
        first = cv2.imread(str(out_dir / "joint1_p_ref.jpg"))
        rep = estimate_shift(first, cv2.resize(end, (960, 540)))
        repeat = [rep.dx * 2, rep.dy * 2]   # 960 폭 이미지 → 1920 기준
        print(f"  복귀 반복성: 처음과 끝 화면 차이 dx {repeat[0]:+.1f}px dy {repeat[1]:+.1f}px")
    except KeyboardInterrupt:
        if loop:
            loop.safe_stop("사용자 Ctrl+C")
        return 1
    except Exception as e:  # noqa: BLE001
        log.error("보정 중단: %s", e)
        if loop:
            loop.safe_stop(f"보정 오류: {e}")
        return 1
    finally:
        if loop:
            loop.stop()
        if d:
            d.close()
        src.stop()
    H, W = cfg.camera.height, cfg.camera.width
    try:
        cal = compute_calib(meas["joint1"], meas["joint4"], W, H, pitch)
    except ValueError as e:
        print("보정 실패:", e)
        return 1
    print(f"\n초점거리 {cal.focal_px:.0f}px → 수평 화각 {cal.hfov_deg:.1f}°, 수직 {cal.vfov_deg:.1f}°")
    print(f"방향: 오른쪽 보기 = joint1 {'+' if cal.pan_dir > 0 else '-'}, 위쪽 보기 = joint4 "
          f"{'+' if cal.tilt_dir > 0 else '-'},  카메라 롤 {cal.roll_deg:+.1f}°,  팬 모델 일치 {cal.pan_gain_ratio:.2f}")
    for n in cal.notes:
        print("  주의:", n)
    doc = {"camera": {"hfov_deg": round(cal.hfov_deg, 2)},
           "servo": {"pan_dir": cal.pan_dir, "tilt_dir": cal.tilt_dir,
                     "camera_roll_deg": round(cal.roll_deg, 2), "calib_pitch_deg": round(pitch, 1)}}
    if not args.dry_save:
        p = write_yaml("config/camera_calib.yaml", doc, f"step6 calibrate {time.strftime('%Y-%m-%d %H:%M')}, "
                       f"delta {args.delta_deg}°, 팬 모델 일치 {cal.pan_gain_ratio:.2f}")
        print("저장:", p)
    (out_dir / "calib.json").write_text(json.dumps({
        "calib": cal.__dict__, "repeat_px": repeat,
        "measures": [{"joint": m.joint, "delta_deg": m.delta_deg, **m.shift.__dict__} for v in meas.values() for m in v]},
        indent=2, ensure_ascii=False, default=float))
    print("측정 이미지·결과:", out_dir)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["save-ready", "show", "go-ready", "calibrate", "teach-ready", "verify-pitch", "go-pose"])
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--enable-motion", action="store_true")
    ap.add_argument("--allow-outside-start", action="store_true",
                    help="go-ready: 한계 밖에서 시작 허용 (안쪽 방향만, 감속)")
    ap.add_argument("--delta-deg", type=float, default=3.0)
    ap.add_argument("--pose", help="go-pose 목표: joint2=-30,joint3=20,joint4=13")
    ap.add_argument("--top-dps", type=float, default=10.0, help="go-pose: 가장 많이 움직이는 관절의 속도")
    ap.add_argument("--save-ready", action="store_true", help="go-pose 도착 후 작업 자세로 저장")
    ap.add_argument("--settle-s", type=float, default=0.4, help="정지 후 사진을 찍기까지 기다림 (카메라 지연 ~0.1s)")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--tol-deg", type=float, default=0.6,
                    help="움직인 관절의 정지 판정 오차 (손목은 카메라 무게로 0.35° 처짐 — 실측)")
    ap.add_argument("--dry-save", action="store_true", help="보정 결과를 파일에 저장하지 않음")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s")
    if args.delta_deg > 6:
        print("delta 는 6° 이하로 제한합니다")
        args.delta_deg = 6.0
    auto = [str(ROOT / p) for p in AUTO_CONFIGS if (ROOT / p).exists()]
    cfg = load_config(auto + args.config, args.set)
    return {"save-ready": cmd_save_ready, "show": cmd_show, "go-ready": cmd_go_ready,
            "calibrate": cmd_calibrate, "teach-ready": cmd_teach_ready,
            "verify-pitch": cmd_verify_pitch, "go-pose": cmd_go_pose}[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
