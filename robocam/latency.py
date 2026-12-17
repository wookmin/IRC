"""단계별 지연 측정.

사용:
    lat = LatencyRecorder()
    with lat.stage("detect"):
        ...
    lat.record("frame_age", seconds)         # 직접 값 기록
    lat.summary()  → {이름: {count, mean, p50, p95, p99, max} (ms)}

스레드 안전. 통계는 최근 window 개 샘플로 계산하고, 전체 샘플 수와 최댓값은 따로 누적한다.
"""
from __future__ import annotations

import csv
import json
import threading
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from .types import now


def percentile_stats(values_ms) -> dict:
    a = np.asarray(values_ms, dtype=float)
    if a.size == 0:
        return {"count": 0}
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


class LatencyRecorder:
    def __init__(self, window: int = 2000, keep_all: bool = False):
        self._window = window
        self._keep_all = keep_all
        self._lock = threading.Lock()
        self._samples: dict[str, deque] = {}
        self._all: dict[str, list] = {}
        self._total: dict[str, int] = {}
        self._max: dict[str, float] = {}

    def record(self, name: str, seconds: float) -> None:
        ms = seconds * 1000.0
        with self._lock:
            if name not in self._samples:
                self._samples[name] = deque(maxlen=self._window)
                self._all[name] = []
                self._total[name] = 0
                self._max[name] = ms
            self._samples[name].append(ms)
            self._total[name] += 1
            self._max[name] = max(self._max[name], ms)
            if self._keep_all:
                self._all[name].append(ms)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = now()
        try:
            yield
        finally:
            self.record(name, now() - t0)

    def summary(self) -> dict:
        with self._lock:
            out = {}
            for name, dq in self._samples.items():
                # keep_all 이면 전체 샘플로, 아니면 최근 window 개로 계산
                s = percentile_stats(self._all[name] if self._keep_all else list(dq))
                s["total_count"] = self._total[name]
                s["max_all_time"] = self._max[name]
                out[name] = s
            return out

    def format(self) -> str:
        rows = [f"{'stage':<22}{'n':>7}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}  (ms)"]
        for name, s in self.summary().items():
            if s.get("count", 0) == 0:
                continue
            rows.append(f"{name:<22}{s['count']:>7}{s['mean']:>9.2f}{s['p50']:>9.2f}"
                        f"{s['p95']:>9.2f}{s['p99']:>9.2f}{s['max']:>9.2f}")
        return "\n".join(rows)

    def dump(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latency_summary.json").write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False), encoding="utf-8")
        if self._keep_all:
            with self._lock, open(out_dir / "latency_samples.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["stage", "ms"])
                for name, vals in self._all.items():
                    for v in vals:
                        w.writerow([name, f"{v:.4f}"])


class RateMeter:
    """이벤트 간격으로 실제 주기(Hz)와 지터를 잰다."""

    def __init__(self, recorder: LatencyRecorder, name: str):
        self._rec = recorder
        self._name = name
        self._last: float | None = None
        self._n = 0
        self._t0: float | None = None

    def tick(self, t: float | None = None) -> None:
        t = now() if t is None else t
        if self._last is not None:
            self._rec.record(self._name, t - self._last)
        else:
            self._t0 = t
        self._last = t
        self._n += 1

    @property
    def rate_hz(self) -> float:
        if self._t0 is None or self._last is None or self._n < 2:
            return 0.0
        return (self._n - 1) / max(self._last - self._t0, 1e-9)
