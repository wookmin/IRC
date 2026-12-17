"""5단계: 라이브 카메라 뷰 + 머리(얼굴) 추적. 모터에는 아무것도 보내지 않는다.

예)
  python scripts/step5_face_view.py                          # 웹캠 라이브 뷰 (config/face.yaml 자동 적용)
  python scripts/step5_face_view.py --robot                  # 관절각도 함께 표시 (읽기 전용)
  python scripts/step5_face_view.py --video clip.mp4         # 녹화 영상으로 확인
  python scripts/step5_face_view.py --no-display --duration 20 --auto-select   # 화면 없이 측정

창 두 개
  view : 원본 + 오버레이. 사람 박스, 머리 박스(색 = 머리 추정 근거), 화면 중심 십자선, 대상 머리까지 오차 화살표·각도
  crop : 대상 머리 기준 디지털 크롭 (7단계 출력 화면의 미리보기)
머리 박스 색: 초록 face(눈·귀) / 하늘 nose / 주황 shoulders(머리 점 없음) / 회색 box(키포인트 없음)

키: 1~9 왼쪽부터 n번째 사람 선택, 마우스 클릭 선택, a 추천 후보(가장 큰 머리) 선택, c 해제,
    r 추적기 초기화, s 스냅샷 저장, p 일시정지, q/Esc 종료,
    [ ] 노출 시간 -/+ (수동 노출일 때), - = 게인 -/+
시작 후 camera.warmup_s 동안의 프레임은 버린다 (자동 화이트밸런스·노출이 자리잡기 전 색이 틀어진 프레임으로
대상을 등록하면 이후 외형 비교가 계속 실패한다 — 실측).
결과: runs/<시각>_step5/ 에 face_log.csv(프레임별 대상 머리), face_stats.json, latency, 스냅샷
"""
from __future__ import annotations

import csv
import json
import logging
import math
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robocam.capture import make_source  # noqa: E402
from robocam.cli import base_parser, config_from_args, run_dir  # noqa: E402
from robocam.config import ROOT  # noqa: E402
from robocam.envinfo import write_json  # noqa: E402
from robocam.identity.features import build_extractors  # noqa: E402
from robocam.identity.identifier import IdentityResult, TargetIdentifier  # noqa: E402
from robocam.identity.select import display_order, track_at_point, track_by_number  # noqa: E402
from robocam.latency import LatencyRecorder, RateMeter  # noqa: E402
from robocam.types import IdentityStatus, Track, now  # noqa: E402
from robocam.vision.camera_model import PinholeModel  # noqa: E402
from robocam.vision.detector import YoloDetector  # noqa: E402
from robocam.vision.framing import CropFramer  # noqa: E402
from robocam.vision.head import HeadEstimate, estimate_head  # noqa: E402
from robocam.vision.overlay import put_text  # noqa: E402
from robocam.vision.pipeline import VisionPipeline, VisionResult  # noqa: E402

log = logging.getLogger("step5")

STATUS_COLOR = {IdentityStatus.CONFIRMED: (0, 220, 0), IdentityStatus.OCCLUDED: (0, 140, 255),
                IdentityStatus.PENDING: (0, 220, 255), IdentityStatus.LOST: (0, 0, 255),
                IdentityStatus.NONE: (200, 200, 200)}
SRC_COLOR = {"face": (0, 230, 0), "nose": (255, 200, 0), "shoulders": (0, 150, 255), "box": (150, 150, 150)}
KP_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12)]


class RobotReader:
    """관절각을 읽기 전용으로 주기적으로 읽는 스레드. 실패해도 뷰는 계속 돈다."""

    def __init__(self, rcfg, hz: float = 5.0):
        from robocam.robot.driver import DynamixelDriver
        self.drv = DynamixelDriver(rcfg, allow_motion=False)
        self.hz = hz
        self.q: dict = {}
        self.err = ""
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True, name="robot-reader")

    def start(self) -> "RobotReader":
        self.drv.connect()
        self.th.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                st = self.drv.read_state()
                self.q = {j: math.degrees(v) for j, v in st.position.items()}
                self.err = ""
            except Exception as e:  # noqa: BLE001
                self.err = str(e)
            time.sleep(1 / self.hz)

    def stop(self) -> None:
        self._stop.set()
        self.th.join(timeout=1)
        self.drv.close()


def heads_for(tracks: list[Track], fcfg) -> dict[int, HeadEstimate]:
    return {t.track_id: estimate_head(t.kpts, t.box_cam, fcfg.kp_conf, fcfg.shoulder_up) for t in tracks}


class TrackAges:
    """트랙별 연속 관측 프레임 수. 한두 프레임만 나타난 오검출을 추천·자동 선택에서 빼기 위해."""

    def __init__(self):
        self.age: dict[int, int] = {}

    def update(self, tracks) -> dict[int, int]:
        cur = {t.track_id for t in tracks}
        self.age = {k: self.age.get(k, 0) + 1 for k in cur}
        return self.age


def suggested(heads: dict[int, HeadEstimate], ages: Optional[dict] = None, min_frames: int = 0,
              scores: Optional[dict] = None, min_score: float = 0.0) -> Optional[int]:
    """선택 전 추천 후보: 충분히 오래 보인(min_frames) 사람 중 가장 큰 머리 (보통 카메라에 가장 가까운 사람)."""
    ok = [k for k in heads if (ages is None or ages.get(k, 0) >= min_frames)
          and (scores is None or scores.get(k, 1.0) >= min_score)]
    return max(ok, key=lambda k: heads[k].width) if ok else None


def draw(img, vr: VisionResult, ir: IdentityResult, heads: dict, sugg: Optional[int], cam: PinholeModel,
         target_head: Optional[HeadEstimate], crop_box, info: str, robot_txt: str) -> np.ndarray:
    out = img.copy()
    H, W = out.shape[:2]
    lw = max(1, W // 960)
    for n, t in enumerate(display_order(vr.tracks), 1):
        x1, y1, x2, y2 = t.box_cam.astype(int)
        is_t = ir.track_id == t.track_id and ir.status in (IdentityStatus.CONFIRMED, IdentityStatus.OCCLUDED)
        col = STATUS_COLOR[ir.status] if is_t else (170, 170, 170)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 * lw if is_t else lw)
        if t.kpts is not None:
            k = t.kpts
            for a, b in KP_EDGES:
                if k[a, 2] > 0.5 and k[b, 2] > 0.5:
                    cv2.line(out, tuple(k[a, :2].astype(int)), tuple(k[b, :2].astype(int)), (120, 120, 120), lw)
            for p in k[:5]:
                if p[2] > 0.5:
                    cv2.circle(out, tuple(p[:2].astype(int)), 3 * lw, (255, 255, 255), -1)
        h = heads.get(t.track_id)
        if h is not None:
            hx1, hy1, hx2, hy2 = h.box.astype(int)
            cv2.rectangle(out, (hx1, hy1), (hx2, hy2), SRC_COLOR[h.source], 2 * lw)
        label = f"[{n}] id{t.track_id}"
        if h is not None:
            label += f" {h.source}/{h.facing}"
        if sugg == t.track_id and not is_t and ir.status == IdentityStatus.NONE:
            label += "  <a: select"
        cv2.putText(out, label, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * lw, col, lw + 1)
    # 화면 중심 십자선
    cx, cy = int(cam.cx), int(cam.cy)
    cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 40 * lw, lw)
    if target_head is not None:
        p = tuple(target_head.center.astype(int))
        cv2.arrowedLine(out, (cx, cy), p, (0, 255, 255), 2 * lw, tipLength=0.05)
        ax, ay = cam.angles(*target_head.center)
        tag = "" if cam.measured else " (FOV est.)"
        cv2.putText(out, f"err {math.degrees(ax):+5.1f} / {math.degrees(ay):+5.1f} deg{tag}",
                    (p[0] + 10, p[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * lw, (0, 255, 255), lw + 1)
    if crop_box is not None:
        bx = crop_box.astype(int)
        cv2.rectangle(out, (bx[0], bx[1]), (bx[2], bx[3]), (255, 0, 255), lw)
    head = f"{ir.status.value.upper()}  {ir.reason}"
    cv2.rectangle(out, (0, 0), (W, 44 * lw), (0, 0, 0), -1)
    put_text(out, head, (10, 34 * lw), 28 * lw, STATUS_COLOR[ir.status], 2 * lw)
    cv2.rectangle(out, (0, H - 70 * lw), (W, H), (0, 0, 0), -1)
    cv2.putText(out, info, (10, H - 42 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * lw, (0, 255, 0), lw + 1)
    cv2.putText(out, robot_txt, (10, H - 12 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * lw, (255, 255, 0), lw + 1)
    return out


def main() -> int:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--save", help="오버레이 영상 저장 경로")
    ap.add_argument("--save-crop", help="크롭 출력 영상 저장 경로")
    ap.add_argument("--robot", action="store_true", help="관절각을 읽기 전용으로 읽어 표시")
    ap.add_argument("--auto-select", action="store_true", help="대상이 없으면 추천 후보(가장 큰 머리)를 자동 선택")
    ap.add_argument("--no-profile", action="store_true", help="config/face.yaml 자동 적용 안 함")
    args = ap.parse_args()
    if not args.no_profile:
        args.config = [str(ROOT / "config/face.yaml")] + list(args.config)
    cfg = config_from_args(args)
    out_dir = run_dir(cfg, "step5")
    write_json(out_dir / "env.json")

    lat = LatencyRecorder(window=cfg.latency.window, keep_all=True)
    det = YoloDetector(cfg.vision)
    if not det.is_pose:
        log.warning("검출 모델이 pose 가 아님 → 머리 위치는 사람 박스로만 추정")
    det.warmup((cfg.camera.height, cfg.camera.width, 3))
    pipe = VisionPipeline(cfg.vision, det, lat, full_frame_tv=True, measure_camera_motion=False)
    ident = TargetIdentifier(cfg.identity, build_extractors(cfg.identity))

    robot = None
    if args.robot:
        try:
            robot = RobotReader(cfg.robot).start()
        except Exception as e:  # noqa: BLE001
            log.warning("로봇 읽기 실패 (뷰는 계속): %s", e)

    src = make_source(cfg)
    src.latency = lat
    src.start()
    win, cwin = "view", "crop"
    state = {"click": None, "scale": 1.0}
    if not args.no_display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.namedWindow(cwin, cv2.WINDOW_NORMAL)

        def on_mouse(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                state["click"] = (x / state["scale"], y / state["scale"])
        cv2.setMouseCallback(win, on_mouse)

    fr = cfg.face.framing
    logf = open(out_dir / "face_log.csv", "w", newline="")
    lw_ = csv.writer(logf)
    lw_.writerow(["frame_id", "t", "status", "track_id", "head_x", "head_y", "head_w", "source", "facing",
                  "err_x_deg", "err_y_deg", "n_tracks", "cap_to_head_ms", "events"])
    rate = RateMeter(lat, "loop.interval")
    status_count: Counter = Counter()
    source_count: Counter = Counter()
    events_count: Counter = Counter()
    framer = cam = None
    track_ages = TrackAges()
    writer = cwriter = None
    last_id, n, t_start, t_report = -1, 0, now(), now()
    paused = False
    snap = 0
    warmup = float(cfg.camera.get("warmup_s", 0) or 0)
    t_first = None
    ctl = dict(cfg.camera.controls_startup)
    expo = ctl.get("exposure_time_absolute") or 250
    gain = ctl.get("gain") or 32
    manual = ctl.get("auto_exposure") == 1
    try:
        while True:
            f = src.read(after_id=last_id, timeout=2.0)
            if f is None:
                h = src.health()
                if h.ended:
                    break
                log.warning("프레임 없음 (카메라 연결 %s)", "끊김" if not h.connected else "정상")
                continue
            last_id = f.frame_id
            if t_first is None:
                t_first = f.t_capture
            if f.t_capture - t_first < warmup:
                continue
            Hh, Ww = f.image.shape[:2]
            if cam is None:
                cam = PinholeModel.from_cfg(cfg.camera, Ww, Hh)
                framer = CropFramer(fr, Ww, Hh)
                log.info("프레임 %dx%d, 화각 %.0f°%s", Ww, Hh, math.degrees(cam.hfov),
                         "" if cam.measured else " (추정)")
            vr = pipe.process(f)
            heads = heads_for(vr.tracks, cfg.face)
            ages = track_ages.update(vr.tracks)
            sugg = suggested(heads, ages, int(cfg.face.suggest_min_frames),
                             {t.track_id: t.score for t in vr.tracks}, float(cfg.face.suggest_min_score))

            if state["click"] is not None:
                tid = track_at_point(vr.tracks, *state["click"])
                state["click"] = None
                if tid is not None:
                    ident.request_select(tid, f.t_capture)
            if args.auto_select and not ident.has_target and sugg is not None:
                ident.request_select(sugg, f.t_capture)

            with lat.stage("identity.total"):
                ir = ident.update(vr.tracks, f.image, f.t_capture, f.frame_id, False)
            th = None
            if ir.track_id is not None and ir.status in (IdentityStatus.CONFIRMED, IdentityStatus.OCCLUDED):
                th = heads.get(ir.track_id)
            crop_box = framer.update(th.center if th else None, th.width if th else None)
            t_head = now()
            lat.record("total.capture_to_head", t_head - f.t_capture)
            rate.tick()
            n += 1
            if ident.has_target:
                status_count[ir.status.value] += 1
            if th is not None:
                source_count[th.source] += 1
            for e in ir.events:
                events_count[e.split(":")[0]] += 1
                log.info("%s", e)
            ex = ey = None
            if th is not None:
                ax, ay = cam.angles(*th.center)
                ex, ey = math.degrees(ax), math.degrees(ay)
            lw_.writerow([f.frame_id, f"{f.t_capture - t_start:.3f}", ir.status.value, ir.track_id,
                          *((f"{v:.1f}" for v in th.center) if th else (None, None)),
                          f"{th.width:.1f}" if th else None, th.source if th else None, th.facing if th else None,
                          f"{ex:.2f}" if ex is not None else None, f"{ey:.2f}" if ey is not None else None,
                          len(vr.tracks), f"{1000 * (t_head - f.t_capture):.1f}", "|".join(ir.events)])

            need_vis = not args.no_display or args.save or args.save_crop
            if need_vis:
                s = lat.summary()
                info = (f"{rate.rate_hz:4.1f}Hz {'exp ' + str(expo) if manual else 'AE'} g{gain} det {s['vision.detect']['p50']:.0f}ms "
                        f"cap->head {1000 * (t_head - f.t_capture):.0f}ms persons {len(vr.tracks)} "
                        f"| 1-9/click/a select, c clear, s snap, q quit")
                if robot is None:
                    rtxt = "robot: off (--robot)"
                elif robot.err:
                    rtxt = f"robot: read error {robot.err[:60]}"
                else:
                    rtxt = "robot " + "  ".join(f"{j[-1] if j.startswith('joint') else j[0]}:{v:+6.1f}"
                                                for j, v in robot.q.items())
                vis = draw(f.image, vr, ir, heads, sugg, cam, th, crop_box, info, rtxt)
                crop = CropFramer.render(f.image, crop_box, int(fr.out_width), int(fr.out_height))
                if args.save:
                    if writer is None:
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src.info().get("fps") or 30, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if args.save_crop:
                    if cwriter is None:
                        cwriter = cv2.VideoWriter(args.save_crop, cv2.VideoWriter_fourcc(*"mp4v"),
                                                  src.info().get("fps") or 30, (crop.shape[1], crop.shape[0]))
                    cwriter.write(crop)
                if not args.no_display:
                    state["scale"] = min(1.0, 1280 / vis.shape[1])
                    show = cv2.resize(vis, None, fx=state["scale"], fy=state["scale"]) \
                        if state["scale"] < 1 else vis
                    cv2.imshow(win, show)
                    cv2.imshow(cwin, cv2.resize(crop, (640, 360)))
                    k = cv2.waitKey(0 if paused else 1) & 0xFF
                    if k in (ord("q"), 27):
                        break
                    if ord("1") <= k <= ord("9"):
                        tid = track_by_number(vr.tracks, k - ord("0"))
                        if tid is not None:
                            ident.request_select(tid, f.t_capture)
                    elif k == ord("a") and sugg is not None:
                        ident.request_select(sugg, f.t_capture)
                    elif k == ord("c"):
                        ident.clear()
                    elif k == ord("r"):
                        pipe.reset()
                    elif k == ord("p"):
                        paused = not paused
                    elif k in (ord("["), ord("]"), ord("-"), ord("=")) and hasattr(src, "apply"):
                        if k in (ord("["), ord("]")):
                            if not manual:
                                src.apply({"auto_exposure": 1})
                                manual = True
                            expo = int(np.clip(expo + (25 if k == ord("]") else -25), 3, 2047))
                            res = src.apply({"exposure_time_absolute": expo})
                        else:
                            gain = int(np.clip(gain + (16 if k == ord("=") else -16), 16, 255))
                            res = src.apply({"gain": gain})
                        log.info("카메라: 노출 %s(%.1fms) 게인 %d → %s", expo if manual else "auto", expo / 10,
                                 gain, [r.status for r in res])
                    elif k == ord("s"):
                        snap += 1
                        cv2.imwrite(str(out_dir / f"snap_{snap:03d}.jpg"), vis)
                        cv2.imwrite(str(out_dir / f"snap_{snap:03d}_crop.jpg"), crop)
                        log.info("스냅샷 %d 저장", snap)

            t = now()
            if t - t_report >= cfg.latency.report_every_s:
                t_report = t
                print(f"\n[{t - t_start:6.1f}s] {rate.rate_hz:.1f} Hz persons {len(vr.tracks)} "
                      f"status {dict(status_count)} head {dict(source_count)}")
                print(lat.format())
            if (args.duration and t - t_start >= args.duration) or (args.max_frames and n >= args.max_frames):
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        if robot:
            robot.stop()
        logf.close()
        for w in (writer, cwriter):
            if w is not None:
                w.release()
        cv2.destroyAllWindows()
        tot = sum(status_count.values())
        hs = src.health()
        stats = {"frames": n, "status_frames": dict(status_count),
                 "status_ratio": {k: v / tot for k, v in status_count.items()} if tot else {},
                 "head_source": dict(source_count), "events": dict(events_count),
                 "dropped_frames": getattr(hs, "dropped", None)}
        (out_dir / "face_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        lat.dump(out_dir)
        print("\n=== 최종 ===")
        print(lat.format())
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        print(f"결과: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
