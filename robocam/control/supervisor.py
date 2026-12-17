"""추적 상태 머신.

INIT      작업 자세로 이동·카메라 안정화 중
OVERVIEW  대상 미선택. 작업 자세 유지
TRACKING  대상 확정 → 서보
OCCLUDED  대상이 다른 사람과 겹침 → 추적기 트랙으로 계속 서보 (식별기는 갤러리 갱신 안 함)
LOST      대상 미확정 (보류·놓침) → 마지막 목표에서 정지. lost_return_s 지나면 작업 자세로 복귀
PAUSED    사용자가 추적을 멈춤 (t 키). 현재 목표 유지
SAFE_STOP 비상 정지 키, 카메라 정지, 모터 통신 장애, 예외. 해제(u 키) 전까지 어떤 목표도 보내지 않음

이 모듈은 '어떤 목표를 보낼지'만 정한다. 실제 정지 동작은 MotorLoop.safe_stop 이 한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..types import IdentityStatus


class Mode(Enum):
    INIT = "INIT"
    OVERVIEW = "OVERVIEW"
    TRACKING = "TRACKING"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"
    PAUSED = "PAUSED"
    SAFE_STOP = "SAFE_STOP"


@dataclass
class Decision:
    mode: Mode
    use_measurement: bool       # 이번 측정으로 서보 필터 갱신
    action: str                 # servo | hold | ready | none
    reason: str = ""


class Supervisor:
    def __init__(self, scfg):
        self.cfg = scfg
        self.mode = Mode.INIT
        self.lost_since: Optional[float] = None
        self.paused = False
        self.safe_reason = ""

    def trip(self, reason: str) -> None:
        self.mode = Mode.SAFE_STOP
        self.safe_reason = reason

    def clear(self) -> None:
        self.mode = Mode.OVERVIEW
        self.safe_reason = ""
        self.lost_since = None

    def ready_done(self) -> None:
        if self.mode == Mode.INIT:
            self.mode = Mode.OVERVIEW

    def step(self, t: float, status: IdentityStatus, has_head: bool, frame_age: float) -> Decision:
        if self.mode == Mode.SAFE_STOP:
            return Decision(self.mode, False, "none", self.safe_reason)
        if self.mode == Mode.INIT:
            return Decision(self.mode, False, "ready", "작업 자세로 이동")
        fresh = frame_age <= float(self.cfg.stale_s)
        if self.paused:
            self.mode = Mode.PAUSED
            return Decision(self.mode, False, "hold", "추적 일시정지")
        if status == IdentityStatus.NONE:
            self.mode = Mode.OVERVIEW
            self.lost_since = None
            return Decision(self.mode, False, "ready", "대상 미선택")
        if status in (IdentityStatus.CONFIRMED, IdentityStatus.OCCLUDED) and has_head:
            self.mode = Mode.TRACKING if status == IdentityStatus.CONFIRMED else Mode.OCCLUDED
            self.lost_since = None
            if not fresh:
                return Decision(self.mode, False, "servo", f"오래된 사진 {1000 * frame_age:.0f}ms → 측정 버림")
            return Decision(self.mode, True, "servo")
        # 보류·놓침
        if self.lost_since is None:
            self.lost_since = t
        self.mode = Mode.LOST
        if t - self.lost_since >= float(self.cfg.lost_return_s):
            return Decision(self.mode, False, "ready", f"{t - self.lost_since:.0f}s 놓침 → 작업 자세 복귀")
        return Decision(self.mode, False, "hold", "대상 확인 중: 정지")
