"""디지털 크롭 구도: 대상 머리를 기준으로 출력 화면을 잘라낸다.

크롭 높이 = 머리 폭 × head_scale (어깨까지 보이는 바스트샷이 기본), 가로는 출력 비율에 맞춘다.
머리를 크롭 세로 head_y 위치(위에서부터 비율)에 둔다. 크롭 중심·크기는 EMA 로 부드럽게 하고
원본 프레임 밖으로 나가지 않게 민다. 대상이 없으면 마지막 크롭을 유지하다가 천천히 전체 화면으로 돌아간다.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class CropFramer:
    def __init__(self, fcfg, frame_w: int, frame_h: int):
        self.aspect = float(fcfg.out_width) / float(fcfg.out_height)
        self.head_scale = float(fcfg.head_scale)
        self.head_y = float(fcfg.head_y)
        self.alpha = float(fcfg.ema_alpha)
        self.release_alpha = float(fcfg.release_alpha)
        self.min_h = float(fcfg.min_crop_height_ratio) * frame_h
        self.W, self.H = frame_w, frame_h
        self.full = np.array([frame_w / 2, frame_h / 2, frame_h], float)   # cx, cy, h
        self.state = self.full.copy()

    def update(self, head_center: Optional[np.ndarray], head_width: Optional[float]) -> np.ndarray:
        if head_center is None or head_width is None:
            self.state += self.release_alpha * (self.full - self.state)
        else:
            h = float(np.clip(head_width * self.head_scale, self.min_h, self.H))
            cy = head_center[1] + (0.5 - self.head_y) * h
            tgt = np.array([head_center[0], cy, h], float)
            self.state += self.alpha * (tgt - self.state)
        return self.box()

    def box(self) -> np.ndarray:
        cx, cy, h = self.state
        h = min(h, self.H, self.W / self.aspect)
        w = h * self.aspect
        x1 = float(np.clip(cx - w / 2, 0, self.W - w))
        y1 = float(np.clip(cy - h / 2, 0, self.H - h))
        return np.array([x1, y1, x1 + w, y1 + h])

    @staticmethod
    def render(image: np.ndarray, box: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
        import cv2
        x1, y1, x2, y2 = box.astype(int)
        crop = image[max(y1, 0):max(y2, 1), max(x1, 0):max(x2, 1)]
        if crop.size == 0:
            return np.zeros((out_h, out_w, 3), np.uint8)
        return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
