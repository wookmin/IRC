"""사람 키포인트(COCO 17점)로 머리 위치·크기를 추정한다.

정면 얼굴 검출기 대신 키포인트를 쓰는 이유: 고개를 돌리거나 뒤돌아도 귀·어깨로 머리 위치를 계속 낼 수 있고,
사람 추적·대상 식별과 같은 검출 결과를 공유한다.

우선순위 (source)
  face      : 눈·귀·코 중 2점 이상 보임 → 그 점들의 중심 (눈높이 ≈ 머리 세로 중심)
  nose      : 코만 보임 → 코에서 약간 위
  shoulders : 머리 점이 없고 양 어깨가 보임 → 어깨 중점에서 어깨폭 × k 만큼 위
  box       : 키포인트를 못 씀 → 사람 박스 위쪽
head_w(머리 폭) 추정: 양 귀 거리 > 양 눈 거리 > 어깨폭 > 박스 폭 순서.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH = 0, 1, 2, 3, 4, 5, 6


@dataclass
class HeadEstimate:
    center: np.ndarray          # [x, y] 웹캠 좌표
    width: float                # 머리 폭 추정 (px)
    source: str                 # face | nose | shoulders | box
    facing: str                 # front | side | back | unknown
    conf: float                 # 사용한 키포인트 신뢰도 평균 (box 면 0)

    @property
    def box(self) -> np.ndarray:
        w = self.width
        h = 1.3 * w
        cx, cy = self.center
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)


def estimate_head(kpts: Optional[np.ndarray], box: np.ndarray, kp_conf: float = 0.5,
                  shoulder_up: float = 0.55) -> HeadEstimate:
    """kpts: (17, 3) [x, y, conf] 또는 None. box: 사람 박스 [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw = max(x2 - x1, 1.0)
    if kpts is None or len(kpts) < 7:
        return _from_box(x1, y1, x2, bw)
    k = np.asarray(kpts, float)
    vis = k[:, 2] >= kp_conf

    def d(a, b):
        return float(np.hypot(*(k[a, :2] - k[b, :2])))

    sh_w = d(L_SH, R_SH) if vis[L_SH] and vis[R_SH] else None
    if vis[L_EAR] and vis[R_EAR]:
        width = 1.15 * d(L_EAR, R_EAR)
    elif vis[L_EYE] and vis[R_EYE]:
        width = 2.4 * d(L_EYE, R_EYE)
    elif sh_w:
        width = 0.5 * sh_w
    else:
        width = 0.35 * bw
    width = max(width, 0.12 * bw, 8.0)   # 옆얼굴에서 눈 간격이 거의 0 이 되는 경우 방지

    eyes = [i for i in (L_EYE, R_EYE) if vis[i]]
    ears = [i for i in (L_EAR, R_EAR) if vis[i]]
    if vis[NOSE] and len(eyes) == 2:
        facing = "front"
    elif vis[NOSE] or eyes:
        facing = "side"
    elif ears or sh_w:
        facing = "back"
    else:
        facing = "unknown"

    pts = eyes + ears
    if len(pts) + int(vis[NOSE]) >= 2:
        if not pts:                       # 코 + ... 는 위에서 걸러지므로 여기 오지 않음
            pts = [NOSE]
        c = k[pts, :2].mean(axis=0)
        if vis[NOSE] and not ears and len(eyes) == 1:
            c = (k[eyes[0], :2] + k[NOSE, :2]) / 2 - [0, 0.05 * width]
        used = pts + ([NOSE] if vis[NOSE] else [])
        return HeadEstimate(c, width, "face", facing, float(k[used, 2].mean()))
    if vis[NOSE]:
        c = k[NOSE, :2] - [0, 0.15 * width]
        return HeadEstimate(c, width, "nose", facing, float(k[NOSE, 2]))
    if sh_w:
        mid = (k[L_SH, :2] + k[R_SH, :2]) / 2
        c = mid - [0, shoulder_up * sh_w]
        return HeadEstimate(c, width, "shoulders", facing, float(k[[L_SH, R_SH], 2].mean()))
    return _from_box(x1, y1, x2, bw)


def _from_box(x1: float, y1: float, x2: float, bw: float) -> HeadEstimate:
    w = 0.35 * bw
    return HeadEstimate(np.array([(x1 + x2) / 2, y1 + 0.65 * w]), w, "box", "unknown", 0.0)
