"""TV 화면 영역 추정과 TV 밖 사람 제외.

2단계에서는 YOLO tv 박스(축 정렬 사각형)를 평활화해 쓴다. 7단계에서 모서리 기반 사각형(quad)과
homography 로 교체하며, 그때는 set_quad() 로 고정 영역을 넣는다.
TV 가 프레임을 거의 채우면 YOLO 가 tv 를 못 찾는 경우가 많아, 마지막 영역을 hold_s 동안 유지한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class TvState:
    box_cam: Optional[np.ndarray]     # [x1,y1,x2,y2] 또는 None
    quad_cam: Optional[np.ndarray]    # (4,2) 좌상·우상·우하·좌하, 알면
    source: str                       # yolo | held | quad | none
    score: float = 0.0


class TvRegion:
    def __init__(self, tcfg, full_frame: bool = False):
        self.cfg = tcfg
        self.full_frame = full_frame
        self._box: Optional[np.ndarray] = None
        self._quad: Optional[np.ndarray] = None
        self._score = 0.0
        self._last_seen: Optional[float] = None
        self.state = TvState(None, None, "none")

    def set_quad(self, quad_cam: Optional[np.ndarray]) -> None:
        """외부(INIT 서보잉)에서 확정한 TV 사각형. None 이면 해제하고 YOLO 로 돌아간다."""
        self._quad = None if quad_cam is None else np.asarray(quad_cam, np.float32).reshape(4, 2)

    def update(self, tvs: np.ndarray, t: float, frame_shape: Optional[tuple] = None) -> TvState:
        if self.full_frame and frame_shape is not None:
            h, w = frame_shape[:2]
            q = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            self.state = TvState(np.array([0, 0, w, h], np.float32), q, "full_frame", 1.0)
            return self.state
        if len(tvs) and frame_shape is not None:
            min_area = float(self.cfg.get("min_area_ratio", 0.0)) * frame_shape[0] * frame_shape[1]
            areas = (tvs[:, 2] - tvs[:, 0]) * (tvs[:, 3] - tvs[:, 1])
            tvs = tvs[areas >= min_area]
        if self._quad is not None:
            q = self._quad
            box = np.array([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], np.float32)
            self.state = TvState(box, q.copy(), "quad", 1.0)
            return self.state
        if len(tvs):
            areas = (tvs[:, 2] - tvs[:, 0]) * (tvs[:, 3] - tvs[:, 1])
            best = tvs[int(np.argmax(areas * tvs[:, 4]))]
            a = float(self.cfg.ema_alpha)
            b = best[:4].astype(np.float32)
            self._box = b if self._box is None else (1 - a) * self._box + a * b
            self._score = float(best[4])
            self._last_seen = t
            self.state = TvState(self._box.copy(), None, "yolo", self._score)
        elif self._box is not None and self._last_seen is not None and t - self._last_seen <= self.cfg.hold_s:
            self.state = TvState(self._box.copy(), None, "held", self._score)
        else:
            self._box = None
            self.state = TvState(None, None, "none")
        return self.state

    def filter_mask(self, boxes: np.ndarray) -> np.ndarray:
        """각 사람 박스가 TV 후보인지 (bool 배열)."""
        n = len(boxes)
        mode = self.cfg.filter
        if n == 0:
            return np.zeros(0, bool)
        if mode == "off":
            return np.ones(n, bool)
        if self.state.box_cam is None:
            return np.ones(n, bool) if mode == "auto" else np.zeros(n, bool)
        return inside_ratio(boxes, self.state, self.cfg.margin_px) >= self.cfg.min_inside_ratio


def inside_ratio(boxes: np.ndarray, st: TvState, margin: float = 0.0) -> np.ndarray:
    """사람 박스 면적 중 TV 영역 안에 들어간 비율."""
    b = boxes[:, :4].astype(np.float32)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6)
    if st.quad_cam is not None:
        out = np.zeros(len(b), np.float32)
        poly = st.quad_cam.astype(np.float32)
        for i, (x1, y1, x2, y2) in enumerate(b):
            rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
            inter, _ = cv2.intersectConvexConvex(rect, poly)
            out[i] = inter / area[i]
        return out
    tx1, ty1, tx2, ty2 = st.box_cam
    ix1 = np.maximum(b[:, 0], tx1 - margin)
    iy1 = np.maximum(b[:, 1], ty1 - margin)
    ix2 = np.minimum(b[:, 2], tx2 + margin)
    iy2 = np.minimum(b[:, 3], ty2 + margin)
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / area


def tv_mask_image(shape: tuple, st: TvState) -> Optional[np.ndarray]:
    """TV 영역만 255 인 마스크 (GMC 영역 제한용). TV 를 모르면 None."""
    if st.box_cam is None:
        return None
    m = np.zeros(shape[:2], np.uint8)
    if st.quad_cam is not None:
        cv2.fillConvexPoly(m, st.quad_cam.astype(np.int32), 255)
    else:
        x1, y1, x2, y2 = st.box_cam.astype(int)
        m[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 255
    return m
