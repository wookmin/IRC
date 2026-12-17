"""OpenManipulator-X 순기구학 (손목 피치축 끝 기준).

ROBOTIS 공개 치수: 베이스→joint2 높이 0.077 m, joint2→joint3 0.130 m(수직 0.128 + 전방 0.024),
joint3→joint4 0.124 m, joint4→도구 끝 0.126 m.
부호 규약(어느 방향이 + 인지)은 ROBOTIS 기본값을 가정했고 실제 로봇에서 검증하지 않았다.
그래서 작업공간 제한은 5단계에서 부호를 실측해 확인하기 전까지 config 에서 꺼 둔다(null).
"""
from __future__ import annotations

import math

import numpy as np

L_BASE = 0.077
L2 = 0.130
L2_ANGLE = math.atan2(0.024, 0.128)     # joint2→joint3 링크가 수직에서 기운 각
L3 = 0.124
L4 = 0.126


def forward(q: dict[str, float], tool_len: float = L4) -> np.ndarray:
    """관절각(rad) → 도구 끝 위치 [x, y, z] (m). q 에 joint1..joint4 필요."""
    q1, q2, q3, q4 = q["joint1"], q["joint2"], q["joint3"], q["joint4"]
    # 수직 평면 안 (r: 수평 거리, z: 높이). joint2=0 이면 첫 링크가 거의 수직
    a2 = math.pi / 2 - L2_ANGLE - q2
    r = L2 * math.cos(a2)
    z = L_BASE + L2 * math.sin(a2)
    a3 = a2 - (math.pi / 2 - L2_ANGLE) - q3       # joint3=0 이면 둘째 링크가 수평
    r += L3 * math.cos(a3)
    z += L3 * math.sin(a3)
    a4 = a3 - q4
    r += tool_len * math.cos(a4)
    z += tool_len * math.sin(a4)
    return np.array([r * math.cos(q1), r * math.sin(q1), z])


def camera_pitch(q: dict[str, float]) -> float:
    """도구 축의 수평 대비 피치 (rad, + 위쪽)."""
    return -(q["joint2"] + q["joint3"] + q["joint4"])


MAX_REACH = L2 + L3          # joint2 축 → 손목(joint4 축) 최대 거리


def wrist_rz(q: dict[str, float]) -> tuple[float, float]:
    """손목(joint4 축) 위치를 수직 평면 (r 수평, z 높이) m 로. r 은 팔이 향한 방향 +, 뒤쪽이면 −."""
    p = forward(q, tool_len=0.0)
    return float(p[0] * math.cos(q["joint1"]) + p[1] * math.sin(q["joint1"])), float(p[2])


def elbow_sign(q: dict[str, float]) -> int:
    """팔꿈치 꺾임 방향 (+1/-1). IK 해를 현재 자세와 같은 쪽으로 고르기 위해."""
    g = -q["joint3"] - (math.pi / 2 - L2_ANGLE)
    return 1 if g >= 0 else -1


def ik_wrist(r: float, z: float, sign: int, max_ratio: float = 0.995) -> tuple[float, float] | None:
    """손목을 (r, z) 에 두는 (joint2, joint3) rad. 닿지 않으면 None. sign: elbow_sign."""
    dx, dz = r, z - L_BASE
    d = math.hypot(dx, dz)
    if d > MAX_REACH * max_ratio or d < abs(L2 - L3) + 1e-3:
        return None
    c = (d * d - L2 * L2 - L3 * L3) / (2 * L2 * L3)
    g = sign * math.acos(max(-1.0, min(1.0, c)))           # 둘째 링크가 첫 링크에서 꺾인 각
    a2 = math.atan2(dz, dx) - math.atan2(L3 * math.sin(g), L2 + L3 * math.cos(g))
    q2 = math.pi / 2 - L2_ANGLE - a2
    q3 = -q2 - (a2 + g)
    return q2, q3
