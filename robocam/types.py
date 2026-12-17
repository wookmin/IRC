"""모듈 사이에 오가는 데이터 타입.

모든 데이터는 frame_id 와 단조 시계(time.perf_counter) 타임스탬프를 가진다.
좌표계는 필드 이름 접미사로 구분한다.
  _cam  : 웹캠 원본 픽셀 좌표 (x 오른쪽, y 아래, 원점 좌상단)
  _tv   : TV 화면 정규 좌표 (0..1, homography 로 펴진 화면 기준)
  _crop : 디지털 크롭 출력 픽셀 좌표
  _joint: 로봇 관절 각도 (rad)
2단계 이후 타입은 인터페이스를 먼저 고정하기 위해 여기에 미리 둔다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


def now() -> float:
    """프로젝트 전체가 쓰는 단조 시계 (초)."""
    return time.perf_counter()


@dataclass
class Frame:
    frame_id: int                 # 소스 안에서 0부터 단조 증가. 버려진 프레임도 번호를 소비한다
    t_capture: float              # read() 가 끝난 시점 (perf_counter). 카메라 내부 지연은 포함 안 됨
    image: np.ndarray             # BGR, 웹캠 원본 좌표계
    t_read_start: float = 0.0     # read() 를 시작한 시점. t_capture - t_read_start = 드라이버 대기 + 디코드
    source_ts: Optional[float] = None   # 영상 파일의 PTS(초). 카메라는 None
    source: str = ""
    meta: dict = field(default_factory=dict)   # 합성 소스의 정답 박스 등 부가 정보

    @property
    def age(self) -> float:
        return now() - self.t_capture


@dataclass
class Detection:
    """한 프레임의 검출 하나 (웹캠 좌표)."""
    box_cam: np.ndarray           # [x1, y1, x2, y2]
    score: float
    class_id: int


@dataclass
class Track:
    """추적기가 내놓는 트랙. track_id 는 추적기 내부 번호이고 '사람의 정체'가 아니다."""
    track_id: int
    box_cam: np.ndarray
    score: float
    frame_id: int
    t_capture: float
    in_tv: bool = True
    kpts: Optional[np.ndarray] = None     # (17, 3) [x, y, conf] 웹캠 좌표. pose 모델일 때만


class IdentityStatus(Enum):
    NONE = "none"             # 대상 미선택
    CONFIRMED = "confirmed"   # 대상 트랙 확정
    PENDING = "pending"       # 후보는 있으나 확정 보류 (점수 차 부족, 투표 미달, 선택 대기 등)
    OCCLUDED = "occluded"     # 대상이 다른 사람과 겹침. 트랙은 따라가되 갤러리 갱신 금지, 분리 후 재확정
    LOST = "lost"


@dataclass
class TargetEstimate:
    """비전 루프 → 제어 루프로 넘어가는 결과."""
    frame_id: int
    t_capture: float
    status: IdentityStatus
    track_id: Optional[int] = None
    point_cam: Optional[np.ndarray] = None     # 목표점 (상체 중심)
    box_cam: Optional[np.ndarray] = None
    confidence: float = 0.0
    scene_cut: bool = False


@dataclass
class JointCommand:
    """제어 루프 → 로봇 드라이버. 단위: rad, rad/s."""
    t: float
    position_joint: dict[str, float] = field(default_factory=dict)
    velocity_joint: dict[str, float] = field(default_factory=dict)
