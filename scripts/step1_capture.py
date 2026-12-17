"""1단계: 캡처 스레드와 지연 측정.

예)
  python scripts/step1_capture.py                       # 웹캠, 화면 표시
  python scripts/step1_capture.py --no-display --duration 15
  python scripts/step1_capture.py --consumer-ms 80      # 느린 소비자 흉내: 프레임이 버려져도 나이가 커지지 않는지
  python scripts/step1_capture.py --video a.mp4 --mode step
  python scripts/step1_capture.py --source synthetic
  python scripts/step1_capture.py --probe-exposure      # 노출 제어가 실제로 먹는지 밝기로 확인
  python scripts/step1_capture.py --g2g                 # 카메라를 모니터에 향하게 하고 화면→캡처 지연 측정

키: q/Esc 종료
결과: runs/<시각>_step1/ 에 latency_summary.json, source_info.json, health.json, env.json
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robocam.capture import CameraSource, make_source  # noqa: E402
from robocam.capture.controls import format_results  # noqa: E402
from robocam.cli import base_parser, config_from_args, run_dir  # noqa: E402
from robocam.envinfo import write_json  # noqa: E402
from robocam.latency import LatencyRecorder, RateMeter  # noqa: E402
from robocam.types import now  # noqa: E402

log = logging.getLogger("step1")


def mean_brightness(src, n=5, settle_s=0.6) -> float:
    time.sleep(settle_s)
    last, vals = -1, []
    while len(vals) < n:
        f = src.read(after_id=last, timeout=2.0)
        if f is None:
            break
        last = f.frame_id
        vals.append(float(cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def probe_exposure(src: CameraSource, cfg) -> dict:
    """수동 노출로 바꿔 짧게/길게 찍어 밝기 차이를 본다. 끝나면 시작 설정으로 되돌린다."""
    out = {}
    out["auto"] = mean_brightness(src)
    res = src.apply({"auto_exposure": 1})
    out["manual_switch"] = res[0].status if res else "n/a"
    for e in (20, 150, 600):
        r = src.apply({"exposure_time_absolute": e})
        out[f"exp_{e}"] = {"brightness": mean_brightness(src), "status": r[0].status if r else "n/a"}
    src.apply(dict(cfg.camera.controls_startup))
    b = [out[f"exp_{e}"]["brightness"] for e in (20, 150, 600)]
    out["effective"] = bool(b[2] - b[0] > 10 and b[0] <= b[1] <= b[2] + 1)
    return out


def _gray_small(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (g.shape[1] // 4, g.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32)


def _avg_frame(src, n=4, settle_s=0.5) -> np.ndarray | None:
    time.sleep(settle_s)
    last, acc = -1, []
    while len(acc) < n:
        f = src.read(after_id=last, timeout=2.0)
        if f is None:
            return None
        last = f.frame_id
        acc.append(_gray_small(f.image))
    return np.mean(acc, axis=0)


def _show(win: str, img: np.ndarray, ms: int) -> None:
    """창이 실제로 그려지도록 여러 번 이벤트 루프를 돌린다."""
    cv2.imshow(win, img)
    t_end = now() + ms / 1000.0
    while now() < t_end:
        cv2.waitKey(10)


def run_g2g(src, lat: LatencyRecorder, cfg, flips: int = 30, exposure: int = 100) -> dict:
    """모니터에 흑/백을 번갈아 띄우고 카메라가 바뀐 밝기를 처음 본 시각까지를 잰다.
    모니터 표시 지연 + 카메라 노출·전송 + 드라이버 + 디코드가 모두 포함된다.

    자동 노출은 흑/백 밝기를 다시 맞춰버리므로 측정 중에는 수동 노출로 고정한다.
    모니터가 프레임 일부만 차지해도 되도록, 흑/백에서 실제로 바뀌는 픽셀만 본다.
    """
    result: dict = {"exposure": exposure}
    if isinstance(src, CameraSource):
        src.apply({"auto_exposure": 1, "exposure_time_absolute": exposure})
    win = "g2g"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    black = np.zeros((720, 1280, 3), np.uint8)
    white = np.full_like(black, 255)
    try:
        _show(win, black, 1500)
        dark = _avg_frame(src)
        _show(win, white, 1000)
        bright = _avg_frame(src)
        if dark is None or bright is None:
            log.error("프레임을 받지 못함")
            return result
        diff = bright - dark
        mask = diff > max(20.0, 0.5 * float(diff.max()))
        frac = float(mask.mean())
        result.update(mask_fraction=frac, diff_max=float(diff.max()))
        if frac < 0.005:
            log.error("흑/백에 반응하는 영역이 거의 없음 (반응 픽셀 %.2f%%, 최대 차이 %.1f). "
                      "카메라가 모니터를 보고 있는지 확인", 100 * frac, float(diff.max()))
            return result
        d_m, b_m = float(dark[mask].mean()), float(bright[mask].mean())
        mid = (d_m + b_m) / 2
        result.update(dark=d_m, bright=b_m, mask_percent=100 * frac)
        log.info("반응 영역 %.1f%%, 흑 %.1f / 백 %.1f", 100 * frac, d_m, b_m)

        state, last_id, ok, miss = True, -1, 0, 0
        rng = np.random.default_rng()
        for _ in range(flips):
            _show(win, white if state else black, int(rng.uniform(400, 800)))
            state = not state
            cv2.imshow(win, white if state else black)
            cv2.waitKey(1)
            t_flip = now()
            hit = False
            while now() < t_flip + 1.0:
                f = src.read(after_id=last_id, timeout=0.5)
                if f is None:
                    continue
                last_id = f.frame_id
                if f.t_capture < t_flip:
                    continue
                m = float(_gray_small(f.image)[mask].mean())
                if (m > mid) == state:
                    lat.record("g2g.display_to_capture", f.t_capture - t_flip)
                    hit = True
                    break
            ok, miss = ok + hit, miss + (not hit)
        result.update(flips_ok=ok, flips_missed=miss)
        return result
    finally:
        cv2.destroyWindow(win)
        if isinstance(src, CameraSource):
            src.apply(dict(cfg.camera.controls_startup))


def main() -> int:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--duration", type=float, default=0, help="초. 0 이면 q 까지")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--consumer-ms", type=float, default=0, help="소비자 처리 시간 흉내 (ms)")
    ap.add_argument("--probe-exposure", action="store_true")
    ap.add_argument("--g2g", action="store_true")
    ap.add_argument("--g2g-exposure", type=int, default=100,
                    help="g2g 측정 중 수동 노출 (V4L2 100us 단위, 기본 10ms)")
    args = ap.parse_args()
    cfg = config_from_args(args)

    out = run_dir(cfg, "step1")
    write_json(out / "env.json")
    lat = LatencyRecorder(window=cfg.latency.window, keep_all=True)
    src = make_source(cfg)
    src.latency = lat
    try:
        src.start()
    except Exception as e:  # noqa: BLE001
        log.error("소스 시작 실패: %s", e)
        return 1
    info = src.info()
    (out / "source_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    log.info("소스: %s", {k: v for k, v in info.items() if k != "controls"})
    if isinstance(src, CameraSource):
        print(format_results(src.control_results))

    id_gaps = 0   # 소비자가 건너뛴 frame_id 수 (= 버려진 프레임)
    try:
        if args.probe_exposure:
            if not isinstance(src, CameraSource):
                log.error("--probe-exposure 는 카메라 소스에서만")
            else:
                r = probe_exposure(src, cfg)
                print(json.dumps(r, indent=2, ensure_ascii=False))
                (out / "probe_exposure.json").write_text(json.dumps(r, indent=2))
            return 0
        if args.g2g:
            r = run_g2g(src, lat, cfg, exposure=args.g2g_exposure)
            print(json.dumps(r, indent=2, ensure_ascii=False))
            (out / "g2g.json").write_text(json.dumps(r, indent=2))
            print(lat.format())
            lat.dump(out)
            return 0

        consumer_rate = RateMeter(lat, "consumer.interval")
        last_id, t_start, t_report = -1, now(), now()
        prev_id = None
        while True:
            f = src.read(after_id=last_id, timeout=2.0)
            t_pick = now()
            if f is None:
                h = src.health()
                if h.ended:
                    log.info("소스 끝")
                    break
                log.warning("2초 동안 새 프레임 없음 (connected=%s, %s)", h.connected, h.last_error)
                continue
            if prev_id is not None and f.frame_id != prev_id + 1:
                id_gaps += f.frame_id - prev_id - 1  # noqa: F841 - finally 에서 기록
            prev_id = last_id = f.frame_id
            lat.record("consumer.pickup_age", t_pick - f.t_capture)
            consumer_rate.tick(t_pick)

            if args.consumer_ms > 0:
                with lat.stage("consumer.work"):
                    time.sleep(args.consumer_ms / 1000.0)

            if not args.no_display:
                with lat.stage("consumer.display"):
                    img = f.image
                    if img.shape[1] > 1280:
                        img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])))
                    else:
                        img = img.copy()
                    h = src.health()
                    txt = (f"id {f.frame_id}  {consumer_rate.rate_hz:4.1f} fps  "
                           f"age {1000 * (now() - f.t_capture):5.1f} ms  drop {h.dropped}")
                    cv2.putText(img, txt, (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)
                    cv2.imshow("step1", img)
                    k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
            lat.record("total.capture_to_done", now() - f.t_capture)

            t = now()
            if t - t_report >= cfg.latency.report_every_s:
                t_report = t
                h = src.health()
                print(f"\n[{t - t_start:6.1f}s] 소비 {consumer_rate.rate_hz:.1f} Hz | "
                      f"published {h.published} delivered {h.delivered} dropped {h.dropped} "
                      f"fail {h.read_failures} reconnect {h.reconnects} connected {h.connected}")
                print(lat.format())
            if args.duration and t - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        cv2.destroyAllWindows()
        h = src.health()
        (out / "health.json").write_text(json.dumps(dict(h.as_dict(), id_gaps=id_gaps), indent=2))
        lat.dump(out)
        print("\n=== 최종 ===")
        print(lat.format())
        iv = lat.summary().get("cap.interval", {})
        want_fps = src.info().get("actual", {}).get("fps") if isinstance(src, CameraSource) else None
        if iv.get("count") and want_fps:
            got = 1000.0 / iv["p50"]
            if got < 0.8 * want_fps:
                log.warning("실제 캡처 %.1f fps < 설정 %.0f fps. 자동 노출(어두운 환경)이나 "
                            "buffer_size=1 을 의심하세요", got, want_fps)
        print(f"health: {h.as_dict()}")
        print(f"결과: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
