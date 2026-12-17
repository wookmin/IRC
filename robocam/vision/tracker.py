"""BoT-SORT 추적기 래퍼.

- Ultralytics BOTSORT 를 그대로 쓰되, 검출은 우리가 넣는다 (TV 밖 사람을 추적 전에 제외하기 위해).
- gmc_method=sparseOptFlow 이면 영역 제한 GMC(MaskedSparseFlowGMC)로 바꿔 끼운다.
  orb/sift/ecc 는 Ultralytics 원본을 쓰며 gmc_region 은 적용되지 않는다.
- reset() 후에도 track_id 가 재사용되지 않도록 오프셋을 더한다.
track_id 는 추적기 내부 번호일 뿐이며 '어느 멤버인가'는 3단계 identity 모듈이 따로 판단한다.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..types import Track
from .gmc import MaskedSparseFlowGMC

log = logging.getLogger(__name__)

_KEYS = ["track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer",
         "match_thresh", "fuse_score", "proximity_thresh", "appearance_thresh", "with_reid"]


class PersonTracker:
    def __init__(self, tcfg, gmc_method: Optional[str] = None, gmc_region: Optional[str] = None):
        self.cfg = tcfg
        self.gmc_method = gmc_method or tcfg.gmc_method
        self.gmc_region = gmc_region or tcfg.gmc_region
        self._offset = 0
        self._max_id = 0
        self.ego_mode = "fallback"
        self.gmc: Optional[MaskedSparseFlowGMC] = None
        self._make()

    def _make(self) -> None:
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import IterableSimpleNamespace
        method = self.gmc_method
        args = IterableSimpleNamespace(
            tracker_type="botsort", model="auto",
            gmc_method="none" if method in ("none", None, "sparseOptFlow") else method,
            **{k: self.cfg[k] for k in _KEYS})
        self.bt = BOTSORT(args)
        if method == "sparseOptFlow":
            self.gmc = MaskedSparseFlowGMC()
            self.bt.gmc = self.gmc
        elif method not in ("none", None) and self.gmc_region == "tv":
            log.warning("gmc_method=%s 는 영역 제한을 지원하지 않음 → 프레임 전체 사용", method)

    @property
    def label(self) -> str:
        return f"{self.gmc_method}/{self.gmc_region}" if self.gmc_method not in ("none", None) else "no-gmc"

    def reset(self) -> None:
        """장면 전환 등: 모든 트랙과 위치 예측을 버린다. 번호는 이어서 증가한다."""
        self._offset = self._max_id
        self._make()

    def update(self, persons: np.ndarray, image: np.ndarray, tv_mask: Optional[np.ndarray],
               frame_id: int, t_capture: float, kpts: Optional[np.ndarray] = None,
               ego_warp: Optional[np.ndarray] = None) -> list[Track]:
        """ego_warp: 관절로 계산한 이전 → 이번 프레임 카메라 움직임 (2x3). 광류 GMC 가 실패할 때 대신 쓴다."""
        from ultralytics.engine.results import Boxes
        if self.gmc is not None:
            self.gmc.set_region(tv_mask if self.gmc_region == "tv" else None)
            self.gmc.external = ego_warp
            self.gmc.external_mode = self.ego_mode
        data = persons[:, :6].astype(np.float32) if len(persons) else np.zeros((0, 6), np.float32)
        out = self.bt.update(Boxes(data, image.shape[:2]), image)
        tracks = []
        for row in out:
            tid = int(row[4]) + self._offset
            self._max_id = max(self._max_id, tid)
            kp = None
            if kpts is not None and len(row) > 7:
                idx = int(row[7])           # 이번 프레임 검출 번호 (트랙 결과의 마지막 열)
                if 0 <= idx < len(kpts):
                    kp = kpts[idx]
            tracks.append(Track(track_id=tid, box_cam=row[:4].copy(), score=float(row[5]),
                                frame_id=frame_id, t_capture=t_capture, kpts=kp))
        return tracks
