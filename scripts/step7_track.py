"""7단계: 팬·틸트로 사람 얼굴(머리) 따라가기. 기본은 dry-run (모터에 아무것도 보내지 않음).

실제 구동 조건: --enable-motion, robot.enable_motion=true, 관절 한계, servo 보정값(6단계), 작업 자세가 모두 있어야 함.
예)
  python scripts/step7_track.py                                   # dry-run: 화면 + 보낼 명령만 계산
  python scripts/step7_track.py --enable-motion --set robot.enable_motion=true
  python scripts/step7_track.py --enable-motion --set robot.enable_motion=true 

키: Space 비상 정지(SAFE_STOP), u 비상 정지 해제, t 추적 일시정지/재개, h 대상 해제 + 작업 자세,
    1~9·클릭·a 대상 선택, c 대상 해제, s 스냅샷, q/Esc 종료 (종료해도 토크는 유지: 팔이 처지지 않게)
dry-run 에서는 카메라가 움직이지 않으므로, 사진을 찍던 순간의 자세로 실제 로봇의 (고정된) 현재 자세를 쓴다.
결과: runs/<시각>_step7/ 에 track_log.csv, track_stats.json, latency
"""
from __future__ import annotations

import csv
import json
import logging
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5_face_view import TrackAges, draw, heads_for, suggested  # noqa: E402

from robocam.capture import make_source  # noqa: E402
from robocam.cli import base_parser, config_from_args, run_dir  # noqa: E402
from robocam.config import ROOT  # noqa: E402
from robocam.control.servo import PanTiltServo, ego_shift_px  # noqa: E402
from robocam.recorder import VideoRecorder  # noqa: E402
from robocam.control.supervisor import Mode, Supervisor  # noqa: E402
from robocam.envinfo import write_json  # noqa: E402
from robocam.identity.features import build_extractors  # noqa: E402
from robocam.identity.identifier import TargetIdentifier  # noqa: E402
from robocam.identity.select import track_at_point, track_by_number  # noqa: E402
from robocam.latency import LatencyRecorder, RateMeter, percentile_stats  # noqa: E402
from robocam.robot.driver import DryRunDriver, DynamixelDriver  # noqa: E402
from robocam.robot.loop import LoopState, MotorLoop, OutOfLimits  # noqa: E402
from robocam.robot.safety import (SafetyLimiter, build_limits, motion_blockers, out_of_limits,  # noqa: E402
                                  workspace_cfg)
from robocam.types import IdentityStatus, now  # noqa: E402
from robocam.vision.camera_model import PinholeModel  # noqa: E402
from robocam.vision.detector import YoloDetector  # noqa: E402
from robocam.vision.framing import CropFramer  # noqa: E402
from robocam.vision.overlay import put_text  # noqa: E402
from robocam.vision.pipeline import VisionPipeline  # noqa: E402

log = logging.getLogger("step7")
AUTO = ["config/face.yaml", "config/robot_limits.yaml", "config/robot_ready.yaml", "config/camera_calib.yaml",
        "config/pitch_verify.yaml"]
MODE_COLOR = {Mode.INIT: (200, 200, 200), Mode.OVERVIEW: (200, 200, 200), Mode.TRACKING: (0, 220, 0),
              Mode.OCCLUDED: (0, 140, 255), Mode.LOST: (0, 220, 255), Mode.PAUSED: (255, 200, 0),
              Mode.SAFE_STOP: (0, 0, 255)}


def tracking_limits(cfg, motion: bool):
    lims = build_limits(cfg.robot, allow_missing=not motion)
    s = cfg.servo
    tilt_v = s.max_tilt_dps
    if s.get("pitch_joints_verified") and s.get("height") and s.height.get("enabled") and tilt_v:
        tilt_v += 2 * float(s.height.max_joint_dps)        # joint4 는 j2·j3 높이 이동만큼 반대로 보상해야 함
    for j, v in (("joint1", s.max_pan_dps), ("joint4", tilt_v)):
        if j in lims and v:
            lims[j].vmax = min(lims[j].vmax, math.radians(v))
    return lims


def main() -> int:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--enable-motion", action="store_true")
    ap.add_argument("--allow-outside-start", action="store_true", help="한계 밖(휴식 자세)에서 시작 허용")
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--auto-select", action="store_true", help="대상이 없으면 가장 큰 머리를 자동 선택")
    ap.add_argument("--switch-every", type=float, default=0,
                    help="평가용: 이 간격(초)마다 대상을 다른 사람(머리가 큰 순)으로 바꿈 → 빠른 팬 반복")
    ap.add_argument("--log-gmc", action="store_true",
                    help="평가용: 관절 기반 화면 이동과 광류로 잰 화면 이동을 함께 기록 (gmc_log.csv)")
    ap.add_argument("--record", nargs="?", const="raw,overlay,crop", default="",
                    help="실행 폴더(runs/..._step7)에 녹화. 값 없이 쓰면 raw,overlay,crop 모두 "
                         "(raw=카메라 원본 1080p, overlay=추적 화면, crop=직캠 크롭 1280x720)")
    ap.add_argument("--save", help="오버레이 영상을 이 경로에 저장 (--record overlay 와 같은 기능)")
    ap.add_argument("--save-crop", help="크롭 영상을 이 경로에 저장 (--record crop 와 같은 기능)")
    args = ap.parse_args()
    args.config = [str(ROOT / p) for p in AUTO if (ROOT / p).exists()] + list(args.config)
    cfg = config_from_args(args)
    if cfg.robot.get("ready_pose_deg") is None or cfg.servo.pan_dir is None:
        print("작업 자세 또는 카메라 보정값이 없습니다. 6단계 save-ready / calibrate 를 먼저 실행하세요.")
        return 2
    joints = list(cfg.robot.control_joints)
    ready = {j: math.radians(float(cfg.robot.ready_pose_deg[j])) for j in joints}

    blockers = motion_blockers(cfg.robot)
    if args.enable_motion and blockers:
        print("실제 구동 거부:\n  - " + "\n  - ".join(blockers))
        return 2
    motion = args.enable_motion
    out_dir = run_dir(cfg, "step7")
    write_json(out_dir / "env.json")
    lat = LatencyRecorder(window=cfg.latency.window, keep_all=True)
    sup = Supervisor(cfg.servo)

    # ---------------------------------------------------------------- 로봇
    static_pose = None
    if motion:
        drv = DynamixelDriver(cfg.robot, allow_motion=True)
        drv.connect()
        drv.set_profile(cfg.robot.profile.velocity, cfg.robot.profile.acceleration)
    else:
        try:
            ro = DynamixelDriver(cfg.robot)
            ro.connect()
            static_pose = {j: ro.read_state().position[j] for j in joints}
            ro.close()
            log.info("dry-run: 실제 로봇 자세(고정)를 카메라 자세로 사용 %s",
                     {j: round(math.degrees(v), 1) for j, v in static_pose.items()})
        except Exception as e:  # noqa: BLE001
            log.warning("로봇 읽기 실패 → 작업 자세를 카메라 자세로 가정: %s", e)
            static_pose = dict(ready)
        drv = DryRunDriver(joints, static_pose, cfg.robot.dry_run.log_every_n, echo=False)
    lim = SafetyLimiter(tracking_limits(cfg, motion), workspace_cfg(cfg.robot), recover=args.allow_outside_start,
                        recover_scale=float(cfg.robot.recover_speed_scale))
    if motion:
        drv.set_torque(True)
    loop = MotorLoop(drv, lim, cfg.robot, lat, on_safe_stop=lambda r: sup.trip(r))
    bad = out_of_limits(drv.read_state().position, lim.limits)
    if bad and not lim.recover:          # 모델을 읽기 전에 빨리 거부
        print("현재 자세가 관절 한계 밖:", bad, "\n휴식 자세에서 시작하려면 --allow-outside-start 를 붙이세요.")
        drv.close()
        return 2

    def pose_at(t):
        return dict(static_pose) if static_pose is not None else loop.pose_at(t)

    # ---------------------------------------------------------------- 비전
    det = YoloDetector(cfg.vision)
    det.warmup((cfg.camera.height, cfg.camera.width, 3))
    pipe = VisionPipeline(cfg.vision, det, lat, full_frame_tv=True, measure_camera_motion=False)
    ident = TargetIdentifier(cfg.identity, build_extractors(cfg.identity))
    # 모터 루프는 모델 준비가 끝난 뒤 시작 (8단계 실측: 모델 로딩 중 루프 주기가 80~90ms 로 밀림)
    try:
        loop.start()
    except OutOfLimits as e:
        print(e)
        drv.close()
        return 2
    src = make_source(cfg)
    src.latency = lat
    src.start()
    win, cwin = "track", "crop"
    ui = {"click": None, "scale": 1.0}
    if not args.no_display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.namedWindow(cwin, cv2.WINDOW_NORMAL)

        def on_mouse(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                ui["click"] = (x / ui["scale"], y / ui["scale"])
        cv2.setMouseCallback(win, on_mouse)

    fr = cfg.face.framing
    servo = cam = framer = None
    track_ages = TrackAges()
    prev_mode = None
    gmc_check = gmc_f = None
    if args.log_gmc:
        from robocam.vision.gmc import MaskedSparseFlowGMC
        gmc_check = MaskedSparseFlowGMC()
        gmc_f = open(out_dir / "gmc_log.csv", "w", newline="")
        gmc_w = csv.writer(gmc_f)
        gmc_w.writerow(["t_capture", "q1_deg", "q4_deg", "ego_dx", "ego_dy", "flow_dx", "flow_dy", "flow_inliers"])
    logf = open(out_dir / "track_log.csv", "w", newline="")
    lw = csv.writer(logf)
    lw.writerow(["t", "frame_id", "mode", "id_status", "track_id", "head_x", "head_y", "err_x_deg", "err_y_deg",
                 "goal_j1_deg", "goal_j4_deg", "cmd_j1_deg", "cmd_j4_deg", "meas_j1_deg", "meas_j4_deg",
                 "moving", "cap_to_cmd_ms", "reason", "events", "meas_j2_deg", "meas_j3_deg", "height_dz_cm"])
    rate = RateMeter(lat, "loop.interval")
    mode_count: Counter = Counter()
    err_track: list = []
    rec: dict[str, VideoRecorder] = {}
    kinds = {k.strip() for k in args.record.split(",") if k.strip()}
    bad_kinds = kinds - {"raw", "overlay", "crop"}
    if bad_kinds:
        print("--record 에는 raw, overlay, crop 만 쓸 수 있습니다:", bad_kinds)
        return 2
    for k in sorted(kinds):
        rec[k] = VideoRecorder(out_dir / f"{k}.mp4", fps=float(cfg.camera.get("fps", 30) or 30))
    if args.save:
        rec["overlay"] = VideoRecorder(args.save)
    if args.save_crop:
        rec["crop"] = VideoRecorder(args.save_crop)
    if rec:
        log.info("녹화: %s", ", ".join(f"{k} → {r.path}" for k, r in rec.items()))
    warmup = float(cfg.camera.get("warmup_s", 0) or 0)
    t_start = now()
    t_first = None
    last_id, last_frame_t = -1, now()
    t_report = now()
    try:
        while True:
            f = src.read(after_id=last_id, timeout=0.1)
            t = now()
            if loop.state == LoopState.SAFE_STOP and sup.mode != Mode.SAFE_STOP:
                sup.trip(loop.safe_stop_reason)
            if f is None:
                if src.health().ended:
                    break
                if t - last_frame_t > float(cfg.servo.camera_stall_s) and sup.mode != Mode.SAFE_STOP \
                        and t_first is not None:
                    loop.safe_stop(f"카메라 프레임 {1000 * (t - last_frame_t):.0f}ms 없음")
                    sup.trip("카메라 정지")
                continue       # 목표 갱신이 끊기면 모터 루프 워치독이 0.3초 뒤 정지 유지로 바꾼다
            last_id, last_frame_t = f.frame_id, t
            if t_first is None:
                t_first = f.t_capture
            if f.t_capture - t_first < warmup:
                if sup.mode == Mode.INIT:
                    loop.set_target(ready)
                continue
            Hh, Ww = f.image.shape[:2]
            if cam is None:
                cam = PinholeModel.from_cfg(cfg.camera, Ww, Hh)
                framer = CropFramer(fr, Ww, Hh)
                servo = PanTiltServo(cfg.servo, cam, ready, limits=lim.limits)
                if servo.height_on:
                    log.info("높이 보조 켬: 손목 높이 %.1f cm, 범위 %+.1f ~ %+.1f cm (도달 범위·관절 한계로 더 좁을 수 있음)",
                             100 * servo.z_ready, 100 * (servo.z_lo - servo.z_ready), 100 * (servo.z_hi - servo.z_ready))
                elif cfg.servo.get("height", {}).get("enabled") and not servo.use_sum:
                    log.warning("높이 보조 꺼짐: joint2·3 피치 방향이 검증되지 않음 (step6_calibrate.py verify-pitch)")
                elif cfg.servo.get("height", {}).get("enabled"):
                    log.warning("높이 보조 꺼짐: 작업 자세에서 손목 높이를 옮길 여유가 없음 (%.1f ~ %+.1f cm). "
                                "팔꿈치를 굽힌 작업 자세로 다시 teach-ready 하세요",
                                100 * (servo.z_lo - servo.z_ready), 100 * (servo.z_hi - servo.z_ready))
                log.info("화각 %.1f°%s, 모드 %s", math.degrees(cam.hfov), "" if cam.measured else "(추정)",
                         "LIVE" if motion else "DRY-RUN")

            # INIT: 작업 자세 도착 확인
            if sup.mode == Mode.INIT:
                loop.set_target(ready)
                m = loop.measured.position if (motion and loop.measured) else loop.cmd
                tol = {j: math.radians(0.8 if j in ("joint1", "joint4") else 2.5) for j in joints}
                if all(abs(m[j] - ready[j]) < tol[j] for j in joints):
                    sup.ready_done()
                    servo.set_goal(ready)
                    log.info("작업 자세 도착 → OVERVIEW")

            # 카메라 자체 움직임: 직전 사진 ~ 이번 사진 사이 관절 변화 → 화면 이동 (추적기·식별기 예측 보정)
            t_img = f.t_capture - float(cfg.servo.camera_delay_s)
            q_img = pose_at(t_img)
            ego = None
            ego_mode = cfg.servo.get("ego_motion", "fallback")
            if q_img is not None and ui.get("q_prev") is not None and ego_mode not in (False, "off"):
                dx, dy = ego_shift_px(ui["q_prev"], q_img, cam, servo.pan_dir, servo.tilt_dir, servo.pitch(q_img),
                                      pitch_joints=servo.pitch_joints)
                ego = np.array([[1, 0, dx], [0, 1, dy]], float)
                pipe.tracker.ego_mode = "replace" if ego_mode == "replace" else "fallback"
            if gmc_check is not None and q_img is not None:
                pv = ui.get("q_prev") or q_img
                edx, edy = ego_shift_px(pv, q_img, cam, servo.pan_dir, servo.tilt_dir, servo.pitch(q_img),
                                        pitch_joints=servo.pitch_joints)
                H = gmc_check.apply(f.image, None)
                gmc_w.writerow([f"{f.t_capture:.4f}", f"{math.degrees(q_img['joint1']):.3f}",
                                f"{math.degrees(q_img['joint4']):.3f}", f"{edx:.2f}", f"{edy:.2f}",
                                f"{H[0, 2]:.2f}", f"{H[1, 2]:.2f}", gmc_check.last.n_inliers])
            ui["q_prev"] = q_img
            vr = pipe.process(f, ego_warp=ego)
            if vr.gmc is not None and vr.gmc.ok:
                ident.apply_camera_motion(vr.gmc.warp)      # 식별기 위치 예측도 카메라 움직임만큼 옮김
            heads = heads_for(vr.tracks, cfg.face)
            ages = track_ages.update(vr.tracks)
            sugg = suggested(heads, ages, int(cfg.face.suggest_min_frames),
                             {t.track_id: t.score for t in vr.tracks}, float(cfg.face.suggest_min_score))
            if ui["click"] is not None:
                tid = track_at_point(vr.tracks, *ui["click"])
                ui["click"] = None
                if tid is not None:
                    ident.request_select(tid, f.t_capture)
                    ui.setdefault("key_events", []).append(f"user_select:{tid}")
            if args.auto_select and not ident.has_target and sugg is not None and sup.mode != Mode.INIT:
                ident.request_select(sugg, f.t_capture)
            if args.switch_every and sup.mode in (Mode.TRACKING, Mode.OVERVIEW) and \
                    t - ui.get("last_switch", t_start) >= args.switch_every:
                cur_tid = ident.tid if ident.has_target else None
                others = sorted((k for k in heads if k != cur_tid), key=lambda k: -heads[k].width)
                if others:
                    ident.request_select(others[0], f.t_capture)
                    ui.setdefault("key_events", []).append(f"user_select:{others[0]}")
                    ui["last_switch"] = t
            with lat.stage("identity.total"):
                ir = ident.update(vr.tracks, f.image, f.t_capture, f.frame_id, False)
            th = None
            if ir.track_id is not None and ir.status in (IdentityStatus.CONFIRMED, IdentityStatus.OCCLUDED):
                th = heads.get(ir.track_id)

            # 제어 ------------------------------------------------------------
            t = now()
            dec = sup.step(t, ir.status, th is not None, t - f.t_capture)
            if dec.use_measurement:
                if q_img is not None:
                    servo.measure(th.center, t_img, q_img)
            q_now = dict(loop.cmd)
            tgt = None
            if dec.action == "servo":
                tgt = servo.command(t, q_now, ready) or servo.hold(q_now, ready)
            elif dec.action == "hold":
                if sup.mode == Mode.LOST and prev_mode not in (Mode.LOST, None):
                    # 대상을 막 놓침: 마지막 목표까지 마저 가지 않고 지금 자리에서 감속 정지
                    stop = {j: loop.cmd[j] + lim.vel.get(j, 0.0) * abs(lim.vel.get(j, 0.0)) /
                            (2 * lim.limits[j].amax) for j in loop.cmd}
                    servo.set_goal(stop)
                tgt = servo.hold(q_now, ready)
            elif dec.action == "ready":
                if sup.mode != Mode.INIT:
                    servo.set_goal(ready)
                    servo.reset()
                tgt = ready
            if tgt is not None and sup.mode != Mode.SAFE_STOP:
                loop.set_target(tgt)
                lat.record("total.capture_to_command", now() - f.t_capture)
            prev_mode = sup.mode
            mode_count[sup.mode.value] += 1
            if sup.mode == Mode.TRACKING and dec.use_measurement:
                err_track.append((servo.dbg.err_x_deg, servo.dbg.err_y_deg))
            crop_box = framer.update(th.center if th else None, th.width if th else None)
            rate.tick()

            meas = loop.measured.position if loop.measured else {}
            g = servo.goal or {}
            d = math.degrees
            lw.writerow([f"{t - t_start:.3f}", f.frame_id, sup.mode.value, ir.status.value, ir.track_id,
                         *((f"{v:.1f}" for v in th.center) if th else (None, None)),
                         f"{servo.dbg.err_x_deg:.2f}" if th else None, f"{servo.dbg.err_y_deg:.2f}" if th else None,
                         *(f"{d(g[j]):.2f}" if j in g else None for j in ("joint1", "joint4")),
                         *(f"{d(loop.cmd[j]):.2f}" for j in ("joint1", "joint4")),
                         *(f"{d(meas[j]):.2f}" if j in meas else None for j in ("joint1", "joint4")),
                         int(servo.moving), f"{1000 * (now() - f.t_capture):.1f}", dec.reason,
                         "|".join(ir.events + ui.pop("key_events", [])),
                         *(f"{d(meas[j]):.2f}" if j in meas else None for j in ("joint2", "joint3")),
                         f"{servo.dbg.height_dz_cm:.1f}"])

            # 화면 -------------------------------------------------------------
            if "raw" in rec:
                rec["raw"].write(f.image, f.t_capture, f.frame_id)
            if not args.no_display or "overlay" in rec or "crop" in rec:
                s = lat.summary()
                info = (f"{rate.rate_hz:4.1f}Hz cap->cmd {s.get('total.capture_to_command', {}).get('p50', 0):.0f}ms "
                        f"| Space STOP  u unlock  t pause  h home  a/1-9/click select  q quit")
                rtxt = "cmd " + "  ".join(f"{j[-1]}:{d(loop.cmd[j]):+6.1f}" for j in joints)
                if meas:
                    rtxt += "   meas " + "  ".join(f"{j[-1]}:{d(meas[j]):+6.1f}" for j in joints)
                vis = draw(f.image, vr, ir, heads, sugg, cam, th, crop_box, info, rtxt)
                lw_ = max(1, vis.shape[1] // 960)
                banner = f"{'LIVE' if motion else 'DRY-RUN'}  {sup.mode.value}  {dec.reason}"
                if servo.moving:
                    banner += "  [moving]"
                cv2.rectangle(vis, (0, 44 * lw_), (vis.shape[1], 92 * lw_), (0, 0, 0), -1)
                put_text(vis, banner, (10, 82 * lw_), 28 * lw_, MODE_COLOR[sup.mode], 2 * lw_)
                if sup.mode == Mode.SAFE_STOP:
                    cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 0, 255), 12 * lw_)
                crop = CropFramer.render(f.image, crop_box, int(fr.out_width), int(fr.out_height))
                if "overlay" in rec:
                    rec["overlay"].write(vis, f.t_capture, f.frame_id)
                if "crop" in rec:
                    rec["crop"].write(crop, f.t_capture, f.frame_id)
                if not args.no_display:
                    ui["scale"] = min(1.0, 1280 / vis.shape[1])
                    show = cv2.resize(vis, None, fx=ui["scale"], fy=ui["scale"]) if ui["scale"] < 1 else vis
                    cv2.imshow(win, show)
                    cv2.imshow(cwin, cv2.resize(crop, (640, 360)))
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord(" "):
                        ui.setdefault("key_events", []).append("user_estop")
                        loop.safe_stop("비상 정지 키")
                        sup.trip("비상 정지 키")
                    elif k == ord("u") and sup.mode == Mode.SAFE_STOP:
                        try:
                            loop.clear_safe_stop()
                            sup.clear()
                            servo.reset()
                            servo.set_goal(dict(loop.cmd))
                            log.info("SAFE_STOP 해제")
                        except OutOfLimits as e:
                            log.error("%s", e)
                    elif k == ord("t"):
                        sup.paused = not sup.paused
                        servo.reset()
                    elif k == ord("h"):
                        ident.clear()
                    elif k in (ord("q"), 27):
                        break
                    elif ord("1") <= k <= ord("9"):
                        tid = track_by_number(vr.tracks, k - ord("0"))
                        if tid is not None:
                            ident.request_select(tid, f.t_capture)
                            ui.setdefault("key_events", []).append(f"user_select:{tid}")
                    elif k == ord("a") and sugg is not None:
                        ident.request_select(sugg, f.t_capture)
                        ui.setdefault("key_events", []).append(f"user_select:{sugg}")
                    elif k == ord("c"):
                        ident.clear()
                    elif k == ord("s"):
                        cv2.imwrite(str(out_dir / f"snap_{int(time.time())}.jpg"), vis)

            if t - t_report >= cfg.latency.report_every_s:
                t_report = t
                print(f"[{t - t_start:6.1f}s] {rate.rate_hz:.1f}Hz {sup.mode.value} modes {dict(mode_count)} "
                      f"goal j1 {d(g.get('joint1', 0)):+.1f} j4 {d(g.get('joint4', 0)):+.1f}")
            if args.duration and t - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        loop.safe_stop("사용자 Ctrl+C")
    except Exception as e:  # noqa: BLE001
        log.exception("예외")
        loop.safe_stop(f"예외: {e!r}")
    finally:
        loop.stop()
        src.stop()
        if motion:
            log.info("종료: 토크 유지 (팔이 처지지 않게). 끄려면 팔을 받치고 step4_robot.py torque-off")
        drv.close()
        logf.close()
        if gmc_f:
            gmc_f.close()
        for r in rec.values():
            r.close()
        cv2.destroyAllWindows()
        e = np.array(err_track) if err_track else np.zeros((0, 2))
        stats = {"motion": motion, "modes": dict(mode_count),
                 "safe_stop": loop.safe_stop_reason or None,
                 "tracking_err_abs_deg": {
                     "x": percentile_stats(np.abs(e[:, 0])) if len(e) else None,
                     "y": percentile_stats(np.abs(e[:, 1])) if len(e) else None}}
        (out_dir / "track_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False, default=float))
        lat.dump(out_dir)
        print("\n=== 최종 ===")
        print(lat.format())
        print(json.dumps(stats, indent=2, ensure_ascii=False, default=float))
        print(f"결과: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
