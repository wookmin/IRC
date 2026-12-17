"""모터 명령 루프 (기본 100Hz, 비전 루프와 별도 스레드).

- 제어기는 set_target() 으로 목표 관절각(rad)만 넣는다. 루프는 매 주기 실제 측정 dt 로 안전 제한을 거쳐
  Sync Write 한다(응답 대기 없음). Sync Read 는 read_every_n 주기마다만 한다.
- 워치독: command_timeout_s 동안 새 목표가 없으면 현재 명령 위치에서 정지(목표 = 현재 명령).
- SAFE_STOP: 통신 연속 실패, 외부 요청(비상 정지 키, 카메라 끊김, 비전 정지, 예외)에서 진입.
  새 목표를 무시하고, torque=hold 면 마지막 측정 위치에 정지 명령을 한 번 보내고 유지, release 면 토크를 끈다.
  해제는 clear_safe_stop() 으로만 한다 (자동 복귀 없음).
"""
from __future__ import annotations

import logging
import bisect
import threading
import time
from collections import deque
from enum import Enum
from typing import Callable, Optional

from ..latency import LatencyRecorder
from ..types import now
from .driver import CommError, JointState, RobotDriver
from .safety import SafetyLimiter, out_of_limits

log = logging.getLogger(__name__)


class LoopState(Enum):
    STOPPED = "stopped"
    RUNNING = "running"
    HOLD = "hold"              # 워치독: 목표 갱신 없음 → 정지 유지
    SAFE_STOP = "safe_stop"


class OutOfLimits(RuntimeError):
    pass


class MotorLoop:
    def __init__(self, driver: RobotDriver, limiter: SafetyLimiter, rcfg,
                 latency: Optional[LatencyRecorder] = None,
                 on_safe_stop: Optional[Callable[[str], None]] = None):
        self.drv = driver
        self.lim = limiter
        self.cfg = rcfg
        self.lat = latency or LatencyRecorder()
        self.on_safe_stop = on_safe_stop
        self.joints = list(limiter.limits)
        self.period = 1.0 / float(rcfg.loop_hz)
        self.read_every = int(rcfg.read_every_n)
        self.timeout = float(rcfg.command_timeout_s)
        self.fail_limit = int(rcfg.comm_fail_limit)
        self.state = LoopState.STOPPED
        self.safe_stop_reason = ""
        self._lock = threading.Lock()
        self._target: Optional[dict[str, float]] = None
        self._target_t = -1e9
        self.cmd: dict[str, float] = {}
        self.measured: Optional[JointState] = None
        self._fails = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.cycles = 0
        # 자세 이력: 비전 결과를 '그 사진을 찍던 순간의 자세' 기준으로 해석하기 위해 (7단계)
        self._hist_lock = threading.Lock()
        self._cmd_hist: deque = deque(maxlen=400)      # (t, {joint: rad}) 매 주기, 약 4초
        self._meas_hist: deque = deque(maxlen=60)      # (t, {joint: rad}) 읽을 때마다, 약 6초

    # ------------------------------------------------------------------ 외부 인터페이스
    def start(self) -> "MotorLoop":
        st = self.drv.read_state()
        bad = out_of_limits(st.position, self.lim.limits)
        if bad and not self.lim.recover:
            raise OutOfLimits("현재 자세가 관절 한계 밖이라 시작 거부: " + ", ".join(bad))
        if bad:
            log.warning("한계 밖 복귀 모드로 시작 (안쪽 방향만, 감속): %s", ", ".join(bad))
        self.measured = st
        self.cmd = {j: st.position[j] for j in self.joints}
        self.lim.reset()
        self.state = LoopState.HOLD
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="motor-loop", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.state != LoopState.SAFE_STOP:
            self.state = LoopState.STOPPED

    def set_target(self, q: dict[str, float]) -> None:
        with self._lock:
            self._target = {j: float(v) for j, v in q.items() if j in self.joints}
            self._target_t = now()

    def safe_stop(self, reason: str) -> None:
        if self.state == LoopState.SAFE_STOP:
            return
        log.error("SAFE_STOP: %s", reason)
        self.state = LoopState.SAFE_STOP
        self.safe_stop_reason = reason
        try:
            if self.cfg.safe_stop.torque in ("release", False):   # YAML 에서 off 는 False 로 읽힌다
                self.drv.set_torque(False)
            else:
                hold = dict(self.cmd)
                if self.measured is not None:
                    hold = {j: self.measured.position.get(j, self.cmd[j]) for j in self.joints}
                self.drv.write_positions(hold)
                self.cmd = hold
        except Exception as e:  # noqa: BLE001 - 정지 중 실패는 기록만
            log.error("SAFE_STOP 명령 전송 실패: %s", e)
        self.lim.reset()
        if self.on_safe_stop:
            self.on_safe_stop(reason)

    def clear_safe_stop(self) -> None:
        """사용자가 명시적으로 해제. 현재 측정 위치에서 다시 시작한다."""
        st = self.drv.read_state()
        bad = out_of_limits(st.position, self.lim.limits)
        if bad and not self.lim.recover:
            raise OutOfLimits("현재 자세가 관절 한계 밖이라 해제 거부: " + ", ".join(bad))
        self.measured = st
        self.cmd = {j: st.position[j] for j in self.joints}
        with self._lock:
            self._target = None
        self.lim.reset()
        self._fails = 0
        self.state = LoopState.HOLD
        self.safe_stop_reason = ""

    # ------------------------------------------------------------------ 루프
    def _run(self) -> None:
        t_last = now()
        t_next = t_last
        while not self._stop.is_set():
            t_next += self.period
            delay = t_next - now()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = now()        # 밀렸으면 따라잡으려 연속 실행하지 않음
            t = now()
            dt = t - t_last
            t_last = t
            self.lat.record("motor.interval", dt)
            try:
                self._cycle(t, dt)
            except Exception as e:  # noqa: BLE001
                self.safe_stop(f"루프 예외: {e!r}")

    def _cycle(self, t: float, dt: float) -> None:
        self.cycles += 1
        if self.state == LoopState.SAFE_STOP:
            if self.cycles % self.read_every == 0:
                self._read(t)
            return
        with self._lock:
            target, tt = self._target, self._target_t
        if target is None or t - tt > self.timeout:
            if self.state == LoopState.RUNNING:
                log.warning("목표 갱신 %.0f ms 없음 → 정지 유지", 1000 * (t - tt))
            self.state = LoopState.HOLD
            target = dict(self.cmd)
        else:
            self.state = LoopState.RUNNING
        t0 = now()
        self.cmd = self.lim.step(self.cmd, target, dt)
        with self._hist_lock:
            self._cmd_hist.append((t, dict(self.cmd)))
        try:
            self.drv.write_positions(self.cmd)
            self._fails = 0
        except CommError as e:
            self._comm_fail(f"write: {e}")
        self.lat.record("motor.write", now() - t0)
        if self.cycles % self.read_every == 0:
            self._read(t)

    def _read(self, t: float) -> None:
        t0 = now()
        try:
            self.measured = self.drv.read_state()
            self._fails = 0
            t_mid = (t0 + now()) / 2          # Sync Read 왕복의 중간을 샘플 시각으로 본다
            with self._hist_lock:
                self._meas_hist.append((t_mid, {j: self.measured.position[j] for j in self.joints}))
        except CommError as e:
            self._comm_fail(f"read: {e}")
        self.lat.record("motor.read", now() - t0)

    def _comm_fail(self, msg: str) -> None:
        self._fails += 1
        log.warning("통신 실패 %d/%d: %s", self._fails, self.fail_limit, msg)
        if self._fails >= self.fail_limit:
            self.safe_stop(f"통신 연속 실패 {self._fails}회 ({msg})")

    def wait_settled(self, target: dict[str, float], tol_deg: float = 0.3, timeout: float = 5.0,
                     keep_sending: bool = True, joints: Optional[list[str]] = None,
                     other_tol_deg: float = 1.5) -> bool:
        """target 을 계속 보내며 명령이 목표에 도달하고 측정 위치가 tol 안에 들어올 때까지 기다린다.
        joints 가 주어지면 그 관절만 tol_deg 로 보고, 나머지는 other_tol_deg 로 본다
        (어깨·팔꿈치는 중력 때문에 정지 상태에서도 0.3~0.5° 처진다 — 실측)."""
        import math as _m
        t0 = now()
        tols = {j: _m.radians(tol_deg if joints is None or j in joints else other_tol_deg) for j in target}
        while now() - t0 < timeout:
            if self.state == LoopState.SAFE_STOP:
                return False
            if keep_sending:
                self.set_target(target)
            m = self.measured
            if m is not None and m.t > t0 and all(abs(self.cmd[j] - target[j]) < 1e-4 for j in target) and \
                    all(abs(m.position[j] - target[j]) < tols[j] for j in target):
                return True
            time.sleep(0.02)
        return False

    def pose_at(self, t: float) -> Optional[dict[str, float]]:
        """시각 t 의 실제 자세 추정. 측정(10Hz)을 선형 보간하고, 마지막 측정 이후는 그동안의 명령 변화량을 더한다."""
        with self._hist_lock:
            meas = list(self._meas_hist)
            cmds = list(self._cmd_hist)
        if not meas:
            return dict(self.cmd) if self.cmd else None
        ts = [m[0] for m in meas]
        i = bisect.bisect_left(ts, t)
        if 0 < i < len(meas):
            (t0, a), (t1, b) = meas[i - 1], meas[i]
            w = (t - t0) / max(t1 - t0, 1e-6)
            return {j: a[j] + w * (b[j] - a[j]) for j in a}
        if i == 0:
            return dict(meas[0][1])
        tl, ql = meas[-1]
        if not cmds:
            return dict(ql)

        def cmd_at(tq):
            k = bisect.bisect_left([c[0] for c in cmds], tq)
            return cmds[min(max(k, 0), len(cmds) - 1)][1]
        ca, cb = cmd_at(tl), cmd_at(t)
        return {j: ql[j] + (cb[j] - ca[j]) for j in ql}

    def tracking_error(self) -> dict[str, float]:
        """명령 - 측정 (rad). 물리적 추종 지연 확인용."""
        if self.measured is None:
            return {}
        return {j: self.cmd[j] - self.measured.position.get(j, self.cmd[j]) for j in self.joints}
