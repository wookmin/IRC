"""장면 전환(Scene Cut) 감지.

TV 영역 안의 영상만 본다. 두 신호를 함께 쓴다.
  - HSV 색 히스토그램 거리: 카메라(로봇팔)가 조금 움직여도 잘 안 변하고, 장면이 바뀌면 크게 변한다
  - 축소 흑백 영상 평균 절대 차이: 히스토그램이 비슷한 다른 장면(같은 무대, 다른 앵글)을 잡는다
두 값이 모두 기준을 넘을 때만 전환으로 본다. 로봇팔이 빠르게 움직이는 중에는 픽셀 차이가 커지므로
히스토그램 조건이 오검출을 막는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class CutResult:
    is_cut: bool
    hist_dist: float
    pixel_diff: float


class SceneCutDetector:
    def __init__(self, scfg):
        self.cfg = scfg
        self._prev_hist: Optional[np.ndarray] = None
        self._prev_small: Optional[np.ndarray] = None
        self._last_cut_t = -1e9
        self._prev_roi: Optional[np.ndarray] = None
        self.roi_changes = 0

    def reset(self) -> None:
        self._prev_hist = self._prev_small = None

    @staticmethod
    def _iou(a, b) -> float:
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    def update(self, image: np.ndarray, roi: Optional[np.ndarray], t: float) -> CutResult:
        # 비교 영역(TV 영역)이 크게 바뀌면 다른 그림을 비교하게 되므로 기준을 새로 잡는다
        same = ((roi is None and self._prev_roi is None) or
                (roi is not None and self._prev_roi is not None and self._iou(roi, self._prev_roi) >= 0.8))
        if not same:
            if self._prev_hist is not None:
                self.roi_changes += 1
            self.reset()
        self._prev_roi = None if roi is None else np.asarray(roi, np.float32).copy()
        if roi is not None:
            x1, y1, x2, y2 = [int(v) for v in roi]
            h, w = image.shape[:2]
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            if x2 - x1 > 16 and y2 - y1 > 16:
                image = image[y1:y2, x1:x2]
        small = cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0, cv2.NORM_L1)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._prev_hist is None:
            self._prev_hist, self._prev_small = hist, gray
            return CutResult(False, 0.0, 0.0)
        hd = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        pd = float(np.abs(gray - self._prev_small).mean())
        self._prev_hist, self._prev_small = hist, gray
        cut = (self.cfg.enabled and hd > self.cfg.hist_thresh and pd > self.cfg.pixel_thresh
               and t - self._last_cut_t >= self.cfg.min_gap_s)
        if cut:
            self._last_cut_t = t
        return CutResult(cut, hd, pd)
