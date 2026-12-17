"""3단계: 대상 식별 + 키·마우스로 대상 선택.

예)
  python scripts/step3_identify.py --video data/kuVNutQeBBA.mp4          # 숫자 키 또는 클릭으로 선택
  python scripts/step3_identify.py --video data/kuVNutQeBBA.mp4 --mode step --no-display \
      --select-at 10:0.55,0.5 --crops-every 2                            # 10초에 화면 (0.55,0.5) 위치 사람 선택
  python scripts/step3_identify.py                                       # 웹캠

키: 1~9 화면 왼쪽부터 n번째 사람 선택, 마우스 왼쪽 클릭 선택, c 대상 해제, r 추적기 초기화,
    p 일시정지, q/Esc 종료
표시: 굵은 초록 = 확정 대상, 주황 = 겹침(OCCLUDED), 노랑 원 = 재확정 위치 게이트, 노랑 점 = 칼만 예측,
      각 박스 아래 작은 글자 = 화면 번호 [n], track_id, 대상 유사도/점수(재확정 중일 때)
결과: runs/<시각>_step3/ 에 identity_log.csv(프레임별), identity_stats.json, latency, target_crops.jpg
"""
from __future__ import annotations

import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robocam.capture import make_source  # noqa: E402
from robocam.cli import base_parser, config_from_args, run_dir  # noqa: E402
from robocam.envinfo import write_json  # noqa: E402
from robocam.identity.features import build_extractors  # noqa: E402
from robocam.identity.identifier import IdentityResult, TargetIdentifier  # noqa: E402
from robocam.identity.select import display_order, parse_select_at, resolve, track_at_point, track_by_number  # noqa: E402
from robocam.latency import LatencyRecorder, RateMeter  # noqa: E402
from robocam.types import IdentityStatus, now  # noqa: E402
from robocam.vision.detector import YoloDetector  # noqa: E402
from robocam.vision.pipeline import VisionPipeline, VisionResult, full_frame_tv  # noqa: E402

log = logging.getLogger("step3")

STATUS_COLOR = {IdentityStatus.CONFIRMED: (0, 220, 0), IdentityStatus.OCCLUDED: (0, 140, 255),
                IdentityStatus.PENDING: (0, 220, 255), IdentityStatus.LOST: (0, 0, 255),
                IdentityStatus.NONE: (200, 200, 200)}


def draw(img, vr: VisionResult, ir: IdentityResult, info: str) -> np.ndarray:
    out = img.copy()
    cand = {c.track_id: c for c in ir.candidates}
    for n, t in enumerate(display_order(vr.tracks), 1):
        x1, y1, x2, y2 = t.box_cam.astype(int)
        is_t = ir.track_id == t.track_id and ir.status in (IdentityStatus.CONFIRMED, IdentityStatus.OCCLUDED)
        col = STATUS_COLOR[ir.status] if is_t else (180, 180, 180)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 5 if is_t else 1)
        txt = f"[{n}] {t.track_id}"
        c = cand.get(t.track_id)
        if c is not None:
            txt += f" {c.s_target:.2f}/{c.score:+.2f}"
        cv2.putText(out, txt, (x1, y2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if is_t:
            cv2.putText(out, "TARGET", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 3)
    if ir.point is not None:
        cv2.drawMarker(out, tuple(ir.point.astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 30, 3)
    if ir.predicted is not None:
        cv2.circle(out, tuple(ir.predicted.astype(int)), 7, (0, 255, 255), -1)
    if ir.status in (IdentityStatus.PENDING, IdentityStatus.LOST) and ir.gate_center is not None:
        if ir.gate_radius is not None:
            cv2.circle(out, tuple(ir.gate_center.astype(int)), int(ir.gate_radius), (0, 255, 255), 2)
    head = f"{ir.status.value.upper()}  {ir.reason}  gal {ir.gallery_size} neg {ir.negative_people}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, head, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, STATUS_COLOR[ir.status], 2)
    cv2.rectangle(out, (0, out.shape[0] - 40), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
    cv2.putText(out, info, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out


def crop_mosaic(crops: list[tuple[float, np.ndarray]], cols: int = 12) -> np.ndarray:
    tiles = []
    for t, c in crops:
        tile = cv2.resize(c, (96, 192)) if c.size else np.zeros((192, 96, 3), np.uint8)
        cv2.putText(tile, f"{t:.0f}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.zeros((192, 96, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows) if rows else np.zeros((192, 96, 3), np.uint8)


def main() -> int:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--save", help="시각화 영상 저장 경로")
    ap.add_argument("--select-at", action="append", default=[],
                    help="스크립트 선택 '초:번호' 또는 '초:x비율,y비율' (영상 시각 기준, 여러 번 가능)")
    ap.add_argument("--crops-every", type=float, default=0, help="이 간격(초)마다 확정 대상 크롭 저장")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = run_dir(cfg, "step3")
    write_json(out_dir / "env.json")

    lat = LatencyRecorder(window=cfg.latency.window, keep_all=True)
    det = YoloDetector(cfg.vision)
    det.warmup()
    pipe = VisionPipeline(cfg.vision, det, lat, full_frame_tv=full_frame_tv(cfg))
    ident = TargetIdentifier(cfg.identity, build_extractors(cfg.identity))
    schedule = sorted(parse_select_at(s) for s in args.select_at)

    src = make_source(cfg)
    src.latency = lat
    src.start()
    win = "step3"
    state = {"click": None, "scale": 1.0}
    if not args.no_display:
        cv2.namedWindow(win)

        def on_mouse(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                state["click"] = (x / state["scale"], y / state["scale"])
        cv2.setMouseCallback(win, on_mouse)

    logf = open(out_dir / "identity_log.csv", "w", newline="")
    lw = csv.writer(logf)
    lw.writerow(["frame_id", "t_src", "status", "track_id", "x1", "y1", "x2", "y2", "px", "py",
                 "confidence", "n_tracks", "events", "reason"])
    rate = RateMeter(lat, "loop.interval")
    status_count: Counter = Counter()
    events_count: Counter = Counter()
    crops: list = []
    next_crop_t = 0.0
    writer = None
    last_id, n, t_start, t_report = -1, 0, now(), now()
    paused = False
    selected_at = None
    try:
        while True:
            f = src.read(after_id=last_id, timeout=2.0)
            if f is None:
                if src.health().ended:
                    break
                continue
            last_id = f.frame_id
            ts = f.source_ts if f.source_ts is not None else f.t_capture - t_start
            vr = pipe.process(f)

            # 선택 입력 --------------------------------------------------------
            while schedule and ts >= schedule[0][0]:
                _, kind, a = schedule.pop(0)
                tid = resolve(vr.tracks, kind, a, f.image.shape)
                log.info("예약 선택 %.1fs %s%s → track %s", ts, kind, a, tid)
                if tid is not None:
                    ident.request_select(tid, f.t_capture)
                    selected_at = ts
            if state["click"] is not None:
                tid = track_at_point(vr.tracks, *state["click"])
                state["click"] = None
                if tid is not None:
                    ident.request_select(tid, f.t_capture)
                    selected_at = ts

            with lat.stage("identity.total"):
                ir = ident.update(vr.tracks, f.image, f.t_capture, f.frame_id, vr.cut.is_cut)
            lat.record("identity.features", ir.feature_ms / 1000)
            lat.record("total.capture_to_identity", now() - f.t_capture)
            rate.tick()
            n += 1
            if ident.has_target:
                status_count[ir.status.value] += 1
            for e in ir.events:
                events_count[e.split(":")[0]] += 1
                log.info("[%.2fs] %s", ts, e)
            b = ir.box if ir.box is not None else [None] * 4
            p = ir.point if ir.point is not None else [None, None]
            lw.writerow([f.frame_id, f"{ts:.3f}", ir.status.value, ir.track_id, *b, *p,
                         f"{ir.confidence:.3f}", len(vr.tracks), "|".join(ir.events), ir.reason])

            if args.crops_every and ir.status == IdentityStatus.CONFIRMED and ts >= next_crop_t \
                    and ir.box is not None:
                x1, y1, x2, y2 = np.clip(ir.box, 0, None).astype(int)
                crops.append((ts, f.image[y1:y2, x1:x2].copy()))
                next_crop_t = ts + args.crops_every

            if not args.no_display or args.save:
                s = lat.summary()
                info = (f"t {ts:6.1f}s {rate.rate_hz:4.1f}Hz det {s['vision.detect']['p50']:.0f}ms "
                        f"id {s['identity.total']['p50']:.0f}ms cap->id {1000 * (now() - f.t_capture):.0f}ms "
                        f"| keys 1-9 / click select, c clear")
                vis = draw(f.image, vr, ir, info)
                if args.save:
                    if writer is None:
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src.info().get("fps") or 30, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if not args.no_display:
                    state["scale"] = min(1.0, 1280 / vis.shape[1])
                    show = cv2.resize(vis, None, fx=state["scale"], fy=state["scale"]) \
                        if state["scale"] < 1 else vis
                    cv2.imshow(win, show)
                    k = cv2.waitKey(0 if paused else 1) & 0xFF
                    if k in (ord("q"), 27):
                        break
                    if ord("1") <= k <= ord("9"):
                        tid = track_by_number(vr.tracks, k - ord("0"))
                        if tid is not None:
                            ident.request_select(tid, f.t_capture)
                            selected_at = ts
                    elif k == ord("c"):
                        ident.clear()
                    elif k == ord("r"):
                        pipe.reset()
                    elif k == ord("p"):
                        paused = not paused

            t = now()
            if t - t_report >= cfg.latency.report_every_s:
                t_report = t
                print(f"\n[{t - t_start:6.1f}s src {ts:6.1f}s] {rate.rate_hz:.1f} Hz status {dict(status_count)}")
                print(lat.format())
            if (args.duration and t - t_start >= args.duration) or (args.max_frames and n >= args.max_frames):
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        logf.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        tot = sum(status_count.values())
        stats = {"frames": n, "selected_at": selected_at,
                 "status_frames": dict(status_count),
                 "status_ratio": {k: v / tot for k, v in status_count.items()} if tot else {},
                 "events": dict(events_count)}
        (out_dir / "identity_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        if crops:
            cv2.imwrite(str(out_dir / "target_crops.jpg"), crop_mosaic(crops))
        lat.dump(out_dir)
        print("\n=== 최종 ===")
        print(lat.format())
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        print(f"결과: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
