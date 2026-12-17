"""7단계 추적 로그(track_log.csv) 평가 지표.

대상 전환(사용자 재선택 또는 다른 track 으로 확정)은 '계단 응답'으로 따로 재고,
정상 추적 오차는 전환 직후 settle_window_s 를 뺀 TRACKING 구간에서만 잰다.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


def _f(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_log(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path)))
    cols = {}
    for k in rows[0].keys() if rows else []:
        vals = [r[k] for r in rows]
        num = [_f(v) for v in vals]
        if k in ("mode", "id_status", "reason", "events"):
            cols[k] = np.array(vals, dtype=object)
        else:
            cols[k] = np.array([np.nan if v is None else v for v in num], float)
    return cols


@dataclass
class StepResponse:
    t: float
    from_track: Optional[int]
    to_track: int
    size_deg: float              # 전환 순간 가로 오차
    settle_s: Optional[float]    # 가로 오차가 settle_tol_deg 안에 들어올 때까지
    overshoot_deg: float         # 반대 부호로 넘어간 최대 오차
    user: bool                   # 사용자 선택에 의한 전환인지 (events 로그가 있을 때만 판단 가능)


@dataclass
class RunMetrics:
    run: str
    duration_s: float
    motion: Optional[bool]
    mode_ratio: dict
    steady_err_x: dict = field(default_factory=dict)      # |오차| deg 통계
    steady_err_y: dict = field(default_factory=dict)
    within_deadband_ratio: Optional[float] = None
    steps: list = field(default_factory=list)
    lost_episodes_s: list = field(default_factory=list)
    safe_stops: list = field(default_factory=list)
    start_stop_per_min: Optional[float] = None            # 움직임 시작 횟수/분 (떨림 지표)
    latency: dict = field(default_factory=dict)
    motor_gaps: dict = field(default_factory=dict)       # 모터 루프 주기 25ms 초과 횟수 (시작 직후 모델 준비 중 포함)
    notes: list = field(default_factory=list)


def stats(a: np.ndarray) -> dict:
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {}
    return {"n": int(len(a)), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def evaluate(run_dir: Path, settle_window_s: float = 1.5, settle_tol_deg: float = 2.5,
             deadband_deg: float = 2.5) -> RunMetrics:
    L = load_log(run_dir / "track_log.csv")
    t = L["t"]
    mode = L["mode"]
    tid = L["track_id"]
    ex, ey = L["err_x_deg"], L["err_y_deg"]
    events = L.get("events", np.array([""] * len(t), dtype=object))
    st_path = run_dir / "track_stats.json"
    motion = json.loads(st_path.read_text()).get("motion") if st_path.exists() else None
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    modes, counts = np.unique(mode, return_counts=True)
    m = RunMetrics(run_dir.name, dur, motion, {k: float(c / len(t)) for k, c in zip(modes, counts)})

    # 대상 전환 (TRACKING 중 track_id 가 바뀐 순간)
    trk = (mode == "TRACKING") | (mode == "OCCLUDED")
    switch_idx = []
    last_id = None
    for i in range(len(t)):
        if trk[i] and np.isfinite(tid[i]):
            if last_id is not None and tid[i] != last_id:
                switch_idx.append(i)
            last_id = tid[i]
        elif mode[i] in ("OVERVIEW",):
            last_id = None
    if "events" not in L:
        m.notes.append("events 열 없음: 대상 전환이 사용자 선택인지 식별기 판단인지 구분 불가")
    for i in switch_idx:
        win = (t >= t[i]) & (t <= t[i] + 4.0) & trk & np.isfinite(ex)
        e = ex[win]
        tt = t[win]
        settle = None
        if len(e):
            ok = np.abs(e) < settle_tol_deg
            # 이후 0.3초 동안 계속 안쪽이면 수렴
            for k in range(len(e)):
                if ok[k] and np.all(ok[(tt >= tt[k]) & (tt <= tt[k] + 0.3)]):
                    settle = float(tt[k] - t[i])
                    break
        s0 = float(ex[i]) if np.isfinite(ex[i]) else 0.0
        over = float(max(0.0, -np.sign(s0) * e.min() if s0 > 0 else e.max())) if len(e) and s0 else 0.0
        ev = " ".join(str(x) for x in events[max(0, i - 3):i + 1])
        prev = tid[:i][trk[:i] & np.isfinite(tid[:i])]
        m.steps.append(asdict(StepResponse(float(t[i]), int(prev[-1]) if len(prev) else None, int(tid[i]),
                                           s0, settle, over, "user_select" in ev)))

    # 정상 추적 구간
    steady = (mode == "TRACKING") & np.isfinite(ex)
    for i in switch_idx:
        steady &= ~((t >= t[i]) & (t < t[i] + settle_window_s))
    first_track = np.argmax(trk) if trk.any() else None
    if first_track is not None:
        steady &= ~((t >= t[first_track]) & (t < t[first_track] + settle_window_s))
    m.steady_err_x = stats(np.abs(ex[steady]))
    m.steady_err_y = stats(np.abs(ey[steady]))
    if steady.any():
        m.within_deadband_ratio = float(np.mean(np.hypot(ex[steady], ey[steady]) < deadband_deg))

    # LOST 구간, SAFE_STOP
    def episodes(mask):
        out, start = [], None
        for i in range(len(t)):
            if mask[i] and start is None:
                start = t[i]
            elif not mask[i] and start is not None:
                out.append(float(t[i] - start))
                start = None
        if start is not None:
            out.append(float(t[-1] - start))
        return out
    m.lost_episodes_s = episodes(mode == "LOST")
    ss = mode == "SAFE_STOP"
    for i in np.flatnonzero(ss & ~np.roll(ss, 1)):
        m.safe_stops.append({"t": float(t[i]), "reason": str(L["reason"][i])})

    mv = L["moving"]
    starts = int(np.sum((mv[1:] == 1) & (mv[:-1] == 0)))
    if dur > 0:
        m.start_stop_per_min = starts / (dur / 60)

    lp = run_dir / "latency_summary.json"
    if lp.exists():
        s = json.loads(lp.read_text())
        for k in ("total.capture_to_command", "motor.interval", "vision.detect", "loop.interval"):
            if k in s:
                m.latency[k] = {q: round(s[k][q], 2) for q in ("p50", "p95", "p99", "max") if q in s[k]}
        mi = s.get("motor.interval", {})
        sp = run_dir / "latency_samples.csv"
        if mi.get("max", 0) > 50 and sp.exists():
            iv = np.array([float(r["ms"]) for r in csv.DictReader(open(sp)) if r.get("stage") == "motor.interval"])
            gaps = np.flatnonzero(iv > 25)
            early = int(np.sum(np.cumsum(iv)[gaps] < 3000)) if len(gaps) else 0
            m.motor_gaps = {"over_25ms": int(len(gaps)), "in_first_3s": early, "max_ms": float(iv.max())}
            if len(gaps) > early:
                m.notes.append(f"모터 루프 25ms 초과 {len(gaps)}회 (시작 3초 이후 {len(gaps) - early}회, 최대 "
                               f"{iv.max():.0f}ms): 비전과 같은 프로세스라 밀림")
    return m


def plot(run_dir: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = load_log(run_dir / "track_log.csv")
    t = L["t"]
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    colors = {"TRACKING": "#2ca02c", "OCCLUDED": "#ff7f0e", "LOST": "#d4b000", "SAFE_STOP": "#d62728",
              "OVERVIEW": "#bbbbbb", "PAUSED": "#1f77b4", "INIT": "#dddddd"}
    for a in ax:
        prev, start = None, t[0]
        for i, md in enumerate(list(L["mode"]) + [None]):
            if md != prev:
                if prev is not None:
                    a.axvspan(start, t[min(i, len(t) - 1)], color=colors.get(prev, "#eee"), alpha=0.12, lw=0)
                prev, start = md, t[min(i, len(t) - 1)]
    ax[0].plot(t, L["err_x_deg"], lw=1, label="err x")
    ax[0].plot(t, L["err_y_deg"], lw=1, label="err y")
    ax[0].axhline(2.5, ls=":", c="k", lw=0.8)
    ax[0].axhline(-2.5, ls=":", c="k", lw=0.8)
    ax[0].set_ylabel("head error (deg)")
    ax[0].legend(loc="upper right")
    for k, lab in (("goal_j1_deg", "goal"), ("cmd_j1_deg", "cmd"), ("meas_j1_deg", "measured")):
        ax[1].plot(t, L[k], lw=1, label=lab)
    ax[1].set_ylabel("joint1 pan (deg)")
    ax[1].legend(loc="upper right")
    for k, lab in (("goal_j4_deg", "goal"), ("cmd_j4_deg", "cmd"), ("meas_j4_deg", "measured")):
        ax[2].plot(t, L[k], lw=1, label=lab)
    ax[2].set_ylabel("joint4 tilt (deg)")
    ax[2].set_xlabel("time (s)  background: mode (green TRACKING, yellow LOST, red SAFE_STOP, grey OVERVIEW)")
    ax[2].legend(loc="upper right")
    fig.suptitle(run_dir.name)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
