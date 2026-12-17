"""관절을 조금 돌렸을 때 화면이 얼마나·어느 방향으로 움직이는지로 카메라를 보정한다.

원리 (핀홀, 회전 중심이 광학 중심 근처라고 가정)
  관절이 Δ 만큼 돌면 화면 중앙 근처 배경은 f·tan(Δ_eff) 픽셀 움직인다.
  - 틸트(joint4) 축은 카메라 가로축과 거의 평행 → Δ_eff = Δ  →  f = |dy| / tan(Δ)
  - 팬(joint1) 축은 세계 수직축. 카메라가 θ 만큼 숙이거나 들려 있으면 Δ_eff = Δ·cosθ (나머지는 화면 회전)
  - 틸트 때 움직인 방향이 화면 세로축에서 기운 각 = 카메라 롤 (장착 기울기, ±90° 로 접음).
카메라가 회전축에서 떨어져 있어 생기는 시차는 배경이 멀수록 작다 (오프셋 5cm, 배경 2m → 약 2.5%).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Shift:
    dx: float           # px, 원본 해상도 기준. 배경이 화면에서 움직인 양 (오른쪽 +)
    dy: float           # px (아래쪽 +)
    rot_deg: float      # 화면 내 회전
    inliers: int
    n_points: int

    @property
    def ok(self) -> bool:
        return self.inliers >= 30 and self.inliers >= 0.4 * self.n_points


def estimate_shift(img_a: np.ndarray, img_b: np.ndarray, work_width: int = 960,
                   mask: Optional[np.ndarray] = None) -> Shift:
    """img_a → img_b 사이 배경 이동 (유사 변환 RANSAC). mask: 특징점을 찾을 영역(255) — 사람 제외용."""
    s = work_width / img_a.shape[1]
    ga = cv2.cvtColor(cv2.resize(img_a, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(img_b, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
    m = cv2.resize(mask, (ga.shape[1], ga.shape[0]), interpolation=cv2.INTER_NEAREST) if mask is not None else None
    pa = cv2.goodFeaturesToTrack(ga, maxCorners=600, qualityLevel=0.01, minDistance=8, mask=m, blockSize=7)
    if pa is None or len(pa) < 10:
        return Shift(0.0, 0.0, 0.0, 0, 0 if pa is None else len(pa))
    pb, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pa, None, winSize=(31, 31), maxLevel=4)
    # 왕복 검사로 잘못된 추적 제거
    pa2, st2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, pb, None, winSize=(31, 31), maxLevel=4)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((pa - pa2).reshape(-1, 2), axis=1) < 1.0)
    a, b = pa.reshape(-1, 2)[good], pb.reshape(-1, 2)[good]
    if len(a) < 10:
        return Shift(0.0, 0.0, 0.0, 0, len(a))
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None:
        return Shift(0.0, 0.0, 0.0, 0, len(a))
    inl = inl.ravel().astype(bool)
    # 화면 중앙 기준 이동: 중심점이 어디로 갔나
    c = np.array([ga.shape[1] / 2, ga.shape[0] / 2])
    c2 = M[:, :2] @ c + M[:, 2]
    d = (c2 - c) / s
    rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    return Shift(float(d[0]), float(d[1]), rot, int(inl.sum()), len(a))


@dataclass
class AxisMeasure:
    joint: str
    delta_deg: float        # 실제(엔코더) 회전량
    shift: Shift

    @property
    def px_per_deg(self) -> np.ndarray:
        return np.array([self.shift.dx, self.shift.dy]) / self.delta_deg


@dataclass
class CameraCalib:
    focal_px: float
    hfov_deg: float
    vfov_deg: float
    pan_dir: int            # 화면 오른쪽을 보려면 joint1 을 이 부호 방향으로
    tilt_dir: int           # 화면 위쪽을 보려면 joint4 를 이 부호 방향으로
    roll_deg: float         # 카메라 장착 롤 (0 = 똑바로)
    pan_gain_ratio: float   # 팬 실측 px/deg ÷ (f·cos(pitch)) 예측. 1 에 가까울수록 모델이 맞음
    pitch_deg: float
    notes: list


def compute_calib(pan: list[AxisMeasure], tilt: list[AxisMeasure], width: int, height: int,
                  pitch_deg: float) -> CameraCalib:
    """pan/tilt: 같은 관절의 +, - 측정 여러 개."""
    notes = []
    tv = np.mean([m.px_per_deg for m in tilt], axis=0)          # 1° 당 [dx, dy]
    pv = np.mean([m.px_per_deg for m in pan], axis=0)
    # 1° 회전에 대한 이동량 → f. tan(1°) 로 나눔
    t1 = math.tan(math.radians(1.0))
    f = float(np.hypot(*tv)) / t1
    if f < 1:
        raise ValueError("틸트 때 화면이 거의 움직이지 않음: 카메라가 팔에 붙어 있지 않거나 배경 특징점 부족")
    # 롤: 틸트로 생긴 이동이 세로축에서 벗어난 각. 관절 부호 규약과 섞이지 않도록 ±90° 로 접는다
    # (거꾸로 장착됐는지는 움직임만으로 구분할 수 없다 — 화면을 보고 판단)
    roll = math.degrees(math.atan2(tv[0], tv[1])) if tv[1] != 0 else 90.0
    if roll > 90:
        roll -= 180
    elif roll < -90:
        roll += 180
    # 부호. 대상이 화면 오른쪽(+x) → 카메라가 오른쪽을 보도록 → 배경은 왼쪽(-dx)으로 가야 함
    pan_dir = -int(np.sign(pv[0])) or 1
    # 대상이 위쪽 → 카메라가 위를 보도록 → 배경은 아래(+dy)로
    tilt_dir = int(np.sign(tv[1])) or 1
    if abs(roll) > 5:
        notes.append(f"카메라가 {roll:.1f}° 기울어 장착됨: 팬·틸트가 서로 섞인다")
    pred = f * t1 * math.cos(math.radians(pitch_deg))
    ratio = abs(pv[0]) / pred if pred > 0 else float("nan")
    if not 0.8 < ratio < 1.25:
        notes.append(f"팬 이동량이 모델 예측의 {ratio:.2f}배: 카메라 피치 추정·시차·배경 거리 확인 필요")
    hfov = 2 * math.degrees(math.atan(width / 2 / f))
    vfov = 2 * math.degrees(math.atan(height / 2 / f))
    for m in pan + tilt:
        if not m.shift.ok:
            notes.append(f"{m.joint} {m.delta_deg:+.1f}° 측정 신뢰 낮음 (inlier {m.shift.inliers}/{m.shift.n_points})")
    return CameraCalib(f, hfov, vfov, pan_dir, tilt_dir, roll, ratio, pitch_deg, notes)
