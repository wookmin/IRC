"""2단계: YOLO + BoT-SORT 추적 시각화.

예)
  python scripts/step2_track.py                                  # 웹캠 (TV 를 비추기)
  python scripts/step2_track.py --video data/x.mp4               # 영상 파일, 실시간 재생
  python scripts/step2_track.py --video data/x.mp4 --mode step --no-display --save out.mp4
  python scripts/step2_track.py --video data/x.mp4 --mode step --compare-gmc   # GMC 방식별 비교
  python scripts/step2_track.py --source synthetic --gt          # YOLO 없이 정답 박스로
  python scripts/step2_track.py --set vision.model=models/yolo11s.pt  # 모델 비교

키: q/Esc 종료, r 추적기 초기화, p 일시정지
표시: 색 박스 = 추적 중(번호는 추적기 track_id), 회색 = TV 밖이라 제외, 파란 테두리 = TV 영역,
      좌상단 화살표 = 방 배경으로 잰 카메라 움직임(노랑)과 TV 영역 전역 움직임(하늘)
결과: runs/<시각>_step2/ 에 latency_summary.json, track_stats.json
"""
from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robocam.capture import make_source  # noqa: E402
from robocam.cli import base_parser, config_from_args, run_dir  # noqa: E402
from robocam.envinfo import write_json  # noqa: E402
from robocam.latency import LatencyRecorder, RateMeter  # noqa: E402
from robocam.types import now  # noqa: E402
from robocam.vision.pipeline import (GroundTruthDetector, VisionPipeline, VisionResult,  # noqa: E402
                                     full_frame_tv)
from robocam.vision.tracker import PersonTracker  # noqa: E402

log = logging.getLogger("step2")


def color_for(tid: int) -> tuple[int, int, int]:
    h = (tid * 47) % 180
    c = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


class TrackStats:
    """정답 없이 볼 수 있는 추적 품질 지표 (GMC 비교용).
    - unique_ids: 만들어진 track_id 수. 사람 수보다 많을수록 끊김/재생성이 많다
    - mean_length: 트랙 평균 길이(프레임)
    - fragments: 같은 id 가 사라졌다 다시 나타난 횟수
    """

    def __init__(self):
        self.first, self.last, self.count = {}, {}, defaultdict(int)
        self.fragments = 0
        self.frames = 0
        self.tracks_per_frame = []

    def update(self, frame_idx: int, tracks) -> None:
        self.frames += 1
        self.tracks_per_frame.append(len(tracks))
        for t in tracks:
            tid = t.track_id
            if tid in self.last and frame_idx - self.last[tid] > 1:
                self.fragments += 1
            self.first.setdefault(tid, frame_idx)
            self.last[tid] = frame_idx
            self.count[tid] += 1

    def summary(self) -> dict:
        lens = list(self.count.values())
        return {"frames": self.frames, "unique_ids": len(self.count),
                "mean_length": float(np.mean(lens)) if lens else 0.0,
                "median_length": float(np.median(lens)) if lens else 0.0,
                "fragments": self.fragments,
                "mean_tracks_per_frame": float(np.mean(self.tracks_per_frame)) if self.tracks_per_frame else 0.0}


def draw(img: np.ndarray, r: VisionResult, info: str) -> np.ndarray:
    out = img.copy()
    if r.tv.box_cam is not None:
        x1, y1, x2, y2 = r.tv.box_cam.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 120, 0), 3)
        cv2.putText(out, f"TV {r.tv.source} {r.tv.score:.2f}", (x1 + 6, y1 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 120, 0), 2)
    for d in r.outside:
        x1, y1, x2, y2 = d[:4].astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (128, 128, 128), 1)
    for t in r.tracks:
        x1, y1, x2, y2 = t.box_cam.astype(int)
        c = color_for(t.track_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 3)
        label = f"{t.track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        cv2.rectangle(out, (x1, y1 - th - 10), (x1 + tw + 10, y1), c, -1)
        cv2.putText(out, label, (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
    # 움직임 화살표 (10배 확대)
    o = np.array([80, 140])
    for g, col in ((r.camera_motion, (0, 220, 255)), (r.gmc, (255, 200, 0))):
        if g is not None and g.ok:
            dx, dy = g.translation
            cv2.arrowedLine(out, tuple(o), tuple((o + 10 * np.array([dx, dy])).astype(int)), col, 3,
                            tipLength=0.3)
    if r.cut.is_cut:
        cv2.putText(out, "SCENE CUT", (out.shape[1] // 2 - 150, 80), cv2.FONT_HERSHEY_SIMPLEX,
                    2.0, (0, 0, 255), 5)
    cv2.rectangle(out, (0, out.shape[0] - 40), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
    cv2.putText(out, info, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out


def main() -> int:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--save", help="시각화 영상 저장 경로 (.mp4)")
    ap.add_argument("--gt", action="store_true", help="합성 소스 정답 박스를 검출로 사용 (YOLO 안 씀)")
    ap.add_argument("--compare-gmc", action="store_true",
                    help="같은 검출로 GMC 설정별 추적기를 함께 돌려 지표 비교")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = run_dir(cfg, "step2")
    write_json(out_dir / "env.json")

    lat = LatencyRecorder(window=cfg.latency.window, keep_all=True)
    if args.gt:
        detector = GroundTruthDetector()
    else:
        from robocam.vision.detector import YoloDetector
        detector = YoloDetector(cfg.vision)
        t0 = now()
        detector.warmup()
        log.info("모델 %s 준비 (%s, half=%s) %.1fs", cfg.vision.model, detector.device,
                 detector.half, now() - t0)

    compare = []
    if args.compare_gmc:
        tc = cfg.vision.tracker
        # ecc 는 클로즈업 구간에서 프레임당 수 초까지 걸려 실시간 비교에서 뺐다 (--set 으로 단독 실험은 가능)
        variants = [("none", "full"), ("sparseOptFlow", "full"), ("sparseOptFlow", "tv")]
        main_label = (tc.gmc_method, tc.gmc_region)
        compare = [PersonTracker(tc, m, rgn) for m, rgn in variants if (m, rgn) != main_label]
    pipe = VisionPipeline(cfg.vision, detector, lat, compare, full_frame_tv=full_frame_tv(cfg))

    src = make_source(cfg)
    src.latency = lat
    src.start()
    log.info("소스: %s", {k: v for k, v in src.info().items() if k != "controls"})

    stats = {pipe.tracker.label: TrackStats()}
    for c in compare:
        stats[c.label] = TrackStats()
    rate = RateMeter(lat, "vision.interval")
    writer = None
    last_id, n, t_start, t_report = -1, 0, now(), now()
    paused = False
    cuts = 0
    try:
        while True:
            f = src.read(after_id=last_id, timeout=2.0)
            if f is None:
                if src.health().ended:
                    break
                log.warning("새 프레임 없음")
                continue
            last_id = f.frame_id
            if isinstance(detector, GroundTruthDetector):
                detector.meta = f.meta
            r = pipe.process(f)
            rate.tick()
            cuts += int(r.cut.is_cut)
            stats[pipe.tracker.label].update(n, r.tracks)
            for label, trs in r.extra_tracks.items():
                stats[label].update(n, trs)
            n += 1

            if not args.no_display or args.save:
                s = lat.summary()
                info = (f"#{f.frame_id} {rate.rate_hz:4.1f}Hz det {s['vision.detect']['p50']:.1f}ms "
                        f"trk {s['vision.track']['p50']:.1f}ms cap->trk {1000 * (r.t_done - r.t_capture):.0f}ms "
                        f"tracks {len(r.tracks)} out {len(r.outside)} cut {cuts} "
                        f"[{pipe.tracker.label}]")
                vis = draw(f.image, r, info)
                if args.save:
                    if writer is None:
                        fps = src.info().get("fps") or 30
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if not args.no_display:
                    show = vis if vis.shape[1] <= 1280 else cv2.resize(
                        vis, (1280, int(vis.shape[0] * 1280 / vis.shape[1])))
                    cv2.imshow("step2", show)
                    k = cv2.waitKey(0 if paused else 1) & 0xFF
                    if k in (ord("q"), 27):
                        break
                    if k == ord("r"):
                        pipe.reset()
                    if k == ord("p"):
                        paused = not paused

            t = now()
            if t - t_report >= cfg.latency.report_every_s:
                t_report = t
                print(f"\n[{t - t_start:6.1f}s] {rate.rate_hz:.1f} Hz, frames {n}, cuts {cuts}, "
                      f"dropped {src.health().dropped}")
                print(lat.format())
            if (args.duration and t - t_start >= args.duration) or (args.max_frames and n >= args.max_frames):
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        summ = {k: v.summary() for k, v in stats.items()}
        summ["_scene_cuts"] = cuts
        (out_dir / "track_stats.json").write_text(json.dumps(summ, indent=2))
        lat.dump(out_dir)
        print("\n=== 최종 ===")
        print(lat.format())
        print(f"\n{'tracker':<24}{'ids':>6}{'mean_len':>10}{'frag':>6}{'trk/frm':>9}")
        for k, v in stats.items():
            s = v.summary()
            print(f"{k:<24}{s['unique_ids']:>6}{s['mean_length']:>10.1f}{s['fragments']:>6}"
                  f"{s['mean_tracks_per_frame']:>9.2f}")
        print(f"scene cuts: {cuts}\n결과: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
