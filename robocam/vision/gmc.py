"""영역을 제한할 수 있는 전역 움직임 추정(GMC).

Ultralytics 의 sparseOptFlow GMC 는 프레임 전체에서 특징점을 뽑는다. 이 시스템에서는 프레임에
  (a) 방 배경   : 로봇팔(카메라) 움직임만 반영
  (b) TV 화면   : 카메라 움직임 + 방송 카메라 움직임
  (c) 춤추는 사람: 각자 움직임 (전역 움직임 추정을 오염시킴)
이 섞여 있다. 이 클래스는 마스크로 영역을 고르고 사람 박스를 빼서 원하는 움직임만 추정한다.
BoT-SORT 내부의 tracker.gmc 를 이 객체로 바꿔 끼운다 (apply / reset_params / method 인터페이스 동일).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class GmcInfo:
    warp: np.ndarray          # 2x3, 이전 프레임 → 현재 프레임 (원본 해상도 픽셀)
    n_features: int
    n_inliers: int
    ok: bool

    @property
    def translation(self) -> tuple[float, float]:
        return float(self.warp[0, 2]), float(self.warp[1, 2])


class MaskedSparseFlowGMC:
    method = "sparseOptFlow-masked"

    def __init__(self, downscale: int = 2, exclude_pad: float = 0.1, max_corners: int = 600):
        self.downscale = downscale
        self.exclude_pad = exclude_pad
        self.max_corners = max_corners
        self._region: Optional[np.ndarray] = None     # 원본 해상도 마스크(255=사용)
        self._invert = False
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_mask: Optional[np.ndarray] = None
        self.last = GmcInfo(np.eye(2, 3), 0, 0, False)
        # 로봇 관절 변화로 계산한 카메라 자체 움직임 (7·8단계). 매 프레임 다시 설정 (쓰고 나면 지움).
        # external_mode: "fallback" = 광류가 실패할 때만 사용 (기본, 8단계 실측: 광류가 전체 화면 이동을 더 정확히 잼)
        #                "replace"  = 항상 이것을 사용
        self.external: Optional[np.ndarray] = None
        self.external_mode = "fallback"

    def set_region(self, region: Optional[np.ndarray], invert: bool = False) -> None:
        """region: 원본 크기 uint8 마스크, None 이면 프레임 전체. invert=True 면 그 바깥만 쓴다."""
        self._region = region
        self._invert = invert

    def reset_params(self) -> None:
        self._prev_gray = None
        self._prev_mask = None

    def _mask(self, shape, detections) -> np.ndarray:
        h, w = shape
        s = self.downscale
        if self._region is None:
            m = np.full((h, w), 255, np.uint8) if not self._invert else np.zeros((h, w), np.uint8)
        else:
            m = cv2.resize(self._region, (w, h), interpolation=cv2.INTER_NEAREST)
            if self._invert:
                m = cv2.bitwise_not(m)
        # 가장자리 10px 제외 (마스크 경계·프레임 경계 특징점 억제)
        m = cv2.erode(m, np.ones((5, 5), np.uint8), iterations=2)
        if detections is not None:
            for x1, y1, x2, y2 in np.asarray(detections, np.float32).reshape(-1, 4):
                pw, ph = (x2 - x1) * self.exclude_pad, (y2 - y1) * self.exclude_pad
                m[max(int((y1 - ph) / s), 0):max(int((y2 + ph) / s), 0),
                  max(int((x1 - pw) / s), 0):max(int((x2 + pw) / s), 0)] = 0
        return m

    def apply(self, raw_frame: np.ndarray, detections=None) -> np.ndarray:
        s = self.downscale
        gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        gray = cv2.resize(gray, (w // s, h // s), interpolation=cv2.INTER_AREA)
        mask = self._mask(gray.shape, detections)
        H = np.eye(2, 3)
        n_feat = n_in = 0
        ok = False
        ext, self.external = self.external, None
        if ext is not None and self.external_mode == "replace":
            H = np.asarray(ext, np.float64).reshape(2, 3)
            self._prev_gray, self._prev_mask = gray, mask
            self.last = GmcInfo(H, -1, -1, True)
            return H
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            pts = cv2.goodFeaturesToTrack(self._prev_gray, maxCorners=self.max_corners,
                                          qualityLevel=0.01, minDistance=3, blockSize=3,
                                          mask=self._prev_mask)
            if pts is not None and len(pts) >= 10:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts, None)
                good = st.reshape(-1).astype(bool)
                p0, p1 = pts[good], nxt[good]
                n_feat = int(len(p0))
                if n_feat >= 10:
                    A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC,
                                                         ransacReprojThreshold=2.0)
                    if A is not None:
                        n_in = int(inl.sum()) if inl is not None else 0
                        if n_in >= 8:
                            H = A.astype(np.float64)
                            H[:, 2] *= s
                            ok = True
        if not ok and ext is not None:          # 광류 실패 (블러 등) → 관절 기반 값
            H, ok = np.asarray(ext, np.float64).reshape(2, 3), True
            n_in = -1
        self._prev_gray, self._prev_mask = gray, mask
        self.last = GmcInfo(H, n_feat, n_in, ok)
        return H
