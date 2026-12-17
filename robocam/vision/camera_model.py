"""핀홀 카메라 모델: 픽셀 ↔ 시선 각도.

화각(hfov)은 6단계에서 실측한다. 그 전에는 config 의 추정값을 쓰고 화면에 '추정'으로 표시한다.
렌즈 왜곡은 무시한다 (화면 중앙 근처로 대상을 모으는 제어에서는 영향이 작다).
"""
from __future__ import annotations

import math


class PinholeModel:
    def __init__(self, width: int, height: int, hfov_deg: float, measured: bool = False):
        self.w, self.h = width, height
        self.hfov = math.radians(hfov_deg)
        self.f = (width / 2) / math.tan(self.hfov / 2)
        self.cx, self.cy = width / 2, height / 2
        self.measured = measured

    @staticmethod
    def from_cfg(ccfg, width: int, height: int) -> "PinholeModel":
        h = ccfg.get("hfov_deg")
        return PinholeModel(width, height, h if h else ccfg.get("hfov_deg_guess", 70.0), measured=bool(h))

    def angles(self, x: float, y: float) -> tuple[float, float]:
        """픽셀 → (수평각, 수직각) rad. 오른쪽 +, 위쪽 +."""
        return math.atan((x - self.cx) / self.f), math.atan((self.cy - y) / self.f)

    @property
    def vfov(self) -> float:
        return 2 * math.atan((self.h / 2) / self.f)
