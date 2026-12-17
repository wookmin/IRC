"""프레임 번호가 정해진 소스(영상 파일, 합성 영상)의 공통 동작.

mode=realtime: 스레드가 원래 fps 에 맞춰 프레임을 흘려보낸다. 소비자가 느리면 프레임이 버려진다.
               실제 카메라와 같은 조건으로 실시간 동작을 확인할 때 쓴다.
mode=step    : 스레드 없음. read() 를 부를 때마다 다음 프레임을 디코드해 돌려준다.
               프레임 손실이 없고 결과가 재현 가능하므로 평가에 쓴다.
"""
from __future__ import annotations

import threading
import time
from abc import abstractmethod
from typing import Optional

import numpy as np

from ..types import Frame, now
from .base import FrameSource, LatestSlot, SourceHealth


class IndexedSource(FrameSource):
    def __init__(self, mode: str = "realtime", loop: bool = False):
        if mode not in ("realtime", "step"):
            raise ValueError(f"mode 는 realtime 또는 step: {mode}")
        self.mode = mode
        self.loop = loop
        self._slot = LatestSlot()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._health = SourceHealth()
        self._index = 0          # 다음에 만들 프레임 번호 (반복 재생해도 계속 증가)
        self._step_lock = threading.Lock()

    # 하위 클래스 구현 ------------------------------------------------------
    @abstractmethod
    def _open(self) -> None: ...

    @abstractmethod
    def _close(self) -> None: ...

    @abstractmethod
    def _next(self) -> Optional[tuple[np.ndarray, float, dict]]:
        """(이미지, 소스 시각 초, meta). 끝이면 None."""

    @abstractmethod
    def _rewind(self) -> None: ...

    @property
    @abstractmethod
    def fps(self) -> float: ...

    # 공통 ------------------------------------------------------------------
    def start(self) -> "IndexedSource":
        self._open()
        self._health.connected = True
        if self.mode == "realtime":
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name=f"{self.name}-rt", daemon=True)
            self._thread.start()
        return self

    def _produce(self) -> Optional[Frame]:
        t0 = now()
        item = self._next()
        if item is None and self.loop:
            self._rewind()
            item = self._next()
        if item is None:
            self._health.ended = True
            return None
        img, ts, meta = item
        f = Frame(frame_id=self._index, t_capture=now(), t_read_start=t0, image=img,
                  source_ts=ts, source=self.name, meta=meta)
        self._index += 1
        return f

    def _loop(self) -> None:
        period = 1.0 / self.fps
        t_start = now()
        n = 0
        last_t = None
        while not self._stop.is_set():
            f = self._produce()
            if f is None:
                self._slot.close()
                return
            # 원래 재생 속도 유지. 디코드가 늦으면 기다리지 않고 바로 다음으로
            due = t_start + n * period
            delay = due - now()
            if delay > 0:
                time.sleep(delay)
                f.t_capture = now()
            n += 1
            if self.latency is not None:
                self.latency.record("cap.read_call", f.t_capture - f.t_read_start)
                if last_t is not None:
                    self.latency.record("cap.interval", f.t_capture - last_t)
            last_t = f.t_capture
            self._slot.publish(f)

    def read(self, after_id: int = -1, timeout: Optional[float] = 1.0) -> Optional[Frame]:
        if self.mode == "realtime":
            return self._slot.get(after_id, timeout)
        with self._step_lock:
            f = self._produce()
            if f is not None:
                self._slot.published += 1
                self._slot.delivered += 1
            return f

    def health(self) -> SourceHealth:
        h = self._health
        h.published, h.delivered, h.dropped = (self._slot.published, self._slot.delivered,
                                               self._slot.dropped)
        return h

    def stop(self) -> None:
        self._stop.set()
        self._slot.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._close()
        self._health.connected = False
