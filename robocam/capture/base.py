"""프레임 소스 공통 인터페이스.

모든 소스는 같은 방식으로 쓴다.
    src.start()
    f = src.read(after_id=last_id, timeout=1.0)   # last_id 보다 새 프레임, 없으면 None
    src.stop()

realtime 소스는 내부 스레드가 계속 프레임을 받아 '최신 1장'만 LatestSlot 에 둔다.
소비자가 느리면 중간 프레임은 버려지고 dropped 로 집계된다. 큐가 쌓여 지연이 늘어나는 일을 막기 위함이다.
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Optional

from ..types import Frame


@dataclass
class SourceHealth:
    connected: bool = False
    ended: bool = False            # 영상 파일 끝
    published: int = 0             # 소스가 만든 프레임 수
    delivered: int = 0             # 소비자가 가져간 프레임 수
    dropped: int = 0               # 아무도 가져가지 않고 덮어써진 프레임 수
    read_failures: int = 0         # 누적 read 실패
    reconnects: int = 0
    last_error: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class LatestSlot:
    """최신 프레임 하나만 보관하는 슬롯. 여러 스레드에서 안전."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Optional[Frame] = None
        self._delivered_id = -1
        self._closed = False
        self.published = 0
        self.delivered = 0
        self.dropped = 0

    def publish(self, frame: Frame) -> None:
        with self._cond:
            if self._frame is not None and self._frame.frame_id > self._delivered_id:
                self.dropped += 1
            self._frame = frame
            self.published += 1
            self._cond.notify_all()

    def get(self, after_id: int = -1, timeout: Optional[float] = 1.0) -> Optional[Frame]:
        with self._cond:
            self._cond.wait_for(
                lambda: self._closed or (self._frame is not None and self._frame.frame_id > after_id),
                timeout=timeout)
            f = self._frame
            if f is not None and f.frame_id > after_id:
                if f.frame_id > self._delivered_id:
                    self._delivered_id = f.frame_id
                    self.delivered += 1
                return f
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed


class FrameSource(ABC):
    name: str = "source"
    latency = None   # LatencyRecorder 를 넣으면 캡처 스레드가 cap.read_call / cap.interval 을 기록

    @abstractmethod
    def start(self) -> "FrameSource": ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def read(self, after_id: int = -1, timeout: Optional[float] = 1.0) -> Optional[Frame]:
        """after_id 보다 새 프레임을 돌려준다. timeout 안에 없거나 소스가 끝났으면 None."""

    @abstractmethod
    def health(self) -> SourceHealth: ...

    @abstractmethod
    def info(self) -> dict:
        """해상도, fps, 포맷 등 실제로 적용된 값."""

    def __enter__(self) -> "FrameSource":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
