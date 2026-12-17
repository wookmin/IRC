"""8단계: 7단계 추적 실행 결과 평가.

예)
  python scripts/step8_evaluate.py                       # runs/ 의 모든 *_step7 실행
  python scripts/step8_evaluate.py runs/20261215_193405_step7 runs/...
결과: 각 실행 폴더에 eval.json, eval.png / runs/eval_<시각>.md 에 비교 표
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robocam.config import ROOT  # noqa: E402
from robocam.evaluate import evaluate, plot  # noqa: E402


def fmt(d: dict, k: str = "p50") -> str:
    return f"{d[k]:.2f}" if d and k in d else "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--live-only", action="store_true", help="실제 구동 실행만")
    args = ap.parse_args()
    runs = [Path(r) for r in args.runs] or sorted((ROOT / "runs").glob("*_step7"))
    rows = []
    for r in runs:
        if not (r / "track_log.csv").exists():
            continue
        m = evaluate(r)
        if args.live_only and not m.motion:
            continue
        (r / "eval.json").write_text(json.dumps(asdict(m), indent=2, ensure_ascii=False))
        plot(r, r / "eval.png")
        rows.append(m)
        print(f"\n== {m.run}  ({m.duration_s:.0f}s, {'LIVE' if m.motion else 'DRY'})")
        print("  모드:", {k: f"{100 * v:.0f}%" for k, v in m.mode_ratio.items()})
        print(f"  정상 추적 |오차| 가로 p50 {fmt(m.steady_err_x)} p95 {fmt(m.steady_err_x, 'p95')}°, "
              f"세로 p50 {fmt(m.steady_err_y)} p95 {fmt(m.steady_err_y, 'p95')}°, "
              f"데드밴드 안 {100 * (m.within_deadband_ratio or 0):.0f}%")
        for s in m.steps:
            print(f"  대상 전환 t={s['t']:.1f}s {s['from_track']}→{s['to_track']} {s['size_deg']:+.1f}°: "
                  f"수렴 {s['settle_s'] if s['settle_s'] is not None else '없음'}s, 넘침 {s['overshoot_deg']:.1f}°"
                  f"{' (사용자 선택)' if s['user'] else ''}")
        if m.lost_episodes_s:
            print("  LOST 구간(s):", [round(x, 1) for x in m.lost_episodes_s])
        for s in m.safe_stops:
            print(f"  SAFE_STOP t={s['t']:.1f}s {s['reason']}")
        print(f"  움직임 시작 {m.start_stop_per_min:.1f}회/분" if m.start_stop_per_min is not None else "")
        print("  지연:", m.latency)
        if m.motor_gaps:
            print("  모터 루프 25ms 초과:", m.motor_gaps)
        for n in m.notes:
            print("  주의:", n)
    if not rows:
        print("평가할 실행이 없습니다")
        return 1
    md = ["| 실행 | 모드 | 길이 | TRACKING | LOST | 정상 오차 가로 p50/p95 | 세로 p50/p95 | 전환 수렴(중앙값) | 시작/분 | cap→cmd p50/p95 | 모터 주기 max |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in rows:
        settles = sorted(s["settle_s"] for s in m.steps if s["settle_s"] is not None)
        med = f"{settles[len(settles) // 2]:.2f}s ({len(settles)}/{len(m.steps)})" if settles else (
            f"-/{len(m.steps)}" if m.steps else "-")
        lat = m.latency.get("total.capture_to_command", {})
        mi = m.latency.get("motor.interval", {})
        md.append(f"| {m.run} | {'LIVE' if m.motion else 'DRY'} | {m.duration_s:.0f}s | "
                  f"{100 * m.mode_ratio.get('TRACKING', 0):.0f}% | {100 * m.mode_ratio.get('LOST', 0):.0f}% | "
                  f"{fmt(m.steady_err_x)}/{fmt(m.steady_err_x, 'p95')} | {fmt(m.steady_err_y)}/{fmt(m.steady_err_y, 'p95')} | "
                  f"{med} | {m.start_stop_per_min or 0:.1f} | {lat.get('p50', '-')}/{lat.get('p95', '-')} | "
                  f"{mi.get('max', '-')} |")
    out = ROOT / "runs" / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.md"
    out.write_text("# 추적 평가\n\n" + "\n".join(md) + "\n")
    print("\n" + "\n".join(md))
    print(f"\n표: {out}\n그래프: 각 실행 폴더의 eval.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
