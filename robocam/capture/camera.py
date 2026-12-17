"""USB 웹캠 소스. 별도 스레드가 계속 읽어 최신 프레임만 유지한다.

연결 끊김: 연속 read 실패가 reconnect_after_failures 를 넘으면 connected=False 로 바꾸고
1초 간격으로 다시 연다. 다시 열리면 제어값을 재적용한다. 소비자는 health().connected 로
상태를 보고 안전 동작(SAFE_STOP)을 결정한다.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Optional

import cv2

from ..types import Frame, now
from .base import FrameSource, LatestSlot, SourceHealth
from .controls import (ControlBackend, ControlResult, OpenCVPropBackend, V4l2CtlBackend,
                       apply_controls)

log = logging.getLogger(__name__)

_BACKENDS = {
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
    "any": cv2.CAP_ANY,
}


def _fourcc_str(v: float) -> str:
    i = int(v)
    return "".join(chr((i >> 8 * k) & 0xFF) for k in range(4)) if i > 0 else "?"


class CameraSource(FrameSource):
    name = "camera"

    def __init__(self, cfg):
        self.cfg = cfg
        dev = cfg.device
        self._device_arg = int(dev) if isinstance(dev, int) or str(dev).isdigit() else str(dev)
        self.device_path = (f"/dev/video{self._device_arg}" if isinstance(self._device_arg, int)
                            else self._device_arg)
        backend = cfg.get("backend", "auto")
        if backend == "auto":
            backend = "v4l2" if sys.platform.startswith("linux") else (
                "avfoundation" if sys.platform == "darwin" else "any")
        self.backend_name = backend
        self._api = _BACKENDS[backend]
        self._cap: Optional[cv2.VideoCapture] = None
        self._slot = LatestSlot()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._health = SourceHealth()
        self._next_id = 0
        self._info: dict = {}
        self.control_results: list[ControlResult] = []
        self.controls: Optional[ControlBackend] = None

    # ---------------------------------------------------------------- 열기·설정
    def _open(self) -> bool:
        cap = cv2.VideoCapture(self._device_arg, self._api)
        if not cap.isOpened():
            self._health.last_error = f"카메라 열기 실패: {self._device_arg} ({self.backend_name})"
            return False
        c = self.cfg
        # 포맷은 해상도보다 먼저 설정해야 MJPG 1080p 가 잡힌다
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*c.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, c.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c.height)
        cap.set(cv2.CAP_PROP_FPS, c.fps)
        buf_ok = cap.set(cv2.CAP_PROP_BUFFERSIZE, c.buffer_size)
        self._cap = cap
        self._info = {
            "device": self.device_path,
            "backend": self.backend_name,
            "requested": {"fourcc": c.fourcc, "width": c.width, "height": c.height,
                          "fps": c.fps, "buffer_size": c.buffer_size},
            "actual": {
                "fourcc": _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "buffer_size": cap.get(cv2.CAP_PROP_BUFFERSIZE) if buf_ok else "unsupported",
            },
        }
        a, r = self._info["actual"], self._info["requested"]
        for k in ("fourcc", "width", "height"):
            if str(a[k]) != str(r[k]):
                log.warning("카메라 %s 요청 %s, 실제 %s", k, r[k], a[k])
        if not buf_ok:
            log.warning("CAP_PROP_BUFFERSIZE 미지원: 최신 프레임 스레드로 대체")
        self.controls = (V4l2CtlBackend(self.device_path)
                         if self.backend_name == "v4l2" and V4l2CtlBackend.supported()
                         else OpenCVPropBackend(cap))
        self.control_results = apply_controls(self.controls, dict(c.get("controls_startup") or {}))
        self._health.connected = True
        return True

    def start(self) -> "CameraSource":
        if not self._open():
            raise RuntimeError(self._health.last_error)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)
        self._thread.start()
        return self

    # ---------------------------------------------------------------- 캡처 스레드
    def _loop(self) -> None:
        fails = 0
        last_t = None
        limit = int(self.cfg.get("reconnect_after_failures", 30))
        while not self._stop.is_set():
            if self._cap is None:
                time.sleep(1.0)
                log.info("카메라 재연결 시도")
                if self._open():
                    self._health.reconnects += 1
                    fails = 0
                continue
            t0 = now()
            ok, img = self._cap.read()
            t1 = now()
            if not ok or img is None:
                fails += 1
                self._health.read_failures += 1
                if fails >= limit:
                    log.error("카메라 연속 %d회 read 실패 → 연결 끊김", fails)
                    self._health.connected = False
                    self._health.last_error = "read 연속 실패"
                    self._cap.release()
                    self._cap = None
                else:
                    time.sleep(0.005)
                continue
            fails = 0
            frame = Frame(frame_id=self._next_id, t_capture=t1, t_read_start=t0,
                          image=img, source=self.name)
            self._next_id += 1
            if self.latency is not None:
                self.latency.record("cap.read_call", t1 - t0)
                if last_t is not None:
                    self.latency.record("cap.interval", t1 - last_t)
            last_t = t1
            self._slot.publish(frame)

    # ---------------------------------------------------------------- 인터페이스
    def read(self, after_id: int = -1, timeout: Optional[float] = 1.0) -> Optional[Frame]:
        return self._slot.get(after_id, timeout)

    def health(self) -> SourceHealth:
        h = self._health
        h.published, h.delivered, h.dropped = (self._slot.published, self._slot.delivered,
                                               self._slot.dropped)
        return h

    def info(self) -> dict:
        return dict(self._info, controls=[r.as_dict() for r in self.control_results])

    def apply(self, controls: dict) -> list[ControlResult]:
        """실행 중 제어 변경 (예: INIT 마지막의 노출 고정)."""
        if self.controls is None:
            return []
        res = apply_controls(self.controls, controls)
        self.control_results.extend(res)
        return res

    def stop(self) -> None:
        self._stop.set()
        self._slot.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._health.connected = False
