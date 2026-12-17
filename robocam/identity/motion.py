"""대상 목표점(웹캠 좌표)의 등속 칼만 필터. 실제 측정 dt 를 쓴다.

상태 [x, y, vx, vy]. 위치 게이트(재확정 후보 제한)와 지연 보정 예측(5단계)에 쓴다.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class PointKalman:
    def __init__(self, accel_noise: float = 2000.0, meas_noise: float = 8.0):
        self.q = accel_noise
        self.r = meas_noise
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.t: Optional[float] = None

    @property
    def valid(self) -> bool:
        return self.x is not None

    def reset(self) -> None:
        self.x = self.P = self.t = None

    def _F(self, dt: float) -> np.ndarray:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        return F

    def _Q(self, dt: float) -> np.ndarray:
        q = self.q ** 2
        g = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = g
        Q[np.ix_([1, 3], [1, 3])] = g
        return Q

    def predict(self, t: float) -> None:
        if self.x is None:
            return
        dt = max(t - self.t, 0.0)
        if dt > 0:
            F = self._F(dt)
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + self._Q(dt)
            self.t = t

    def update(self, z: np.ndarray, t: float) -> None:
        z = np.asarray(z, float).reshape(2)
        if self.x is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([self.r ** 2, self.r ** 2, 500.0 ** 2, 500.0 ** 2])
            self.t = t
            return
        self.predict(t)
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1
        S = H @ self.P @ H.T + np.eye(2) * self.r ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P

    def position(self, t: Optional[float] = None) -> Optional[np.ndarray]:
        """t 시점 예측 위치 (상태는 바꾸지 않음)."""
        if self.x is None:
            return None
        if t is None or self.t is None:
            return self.x[:2].copy()
        dt = t - self.t
        return self.x[:2] + self.x[2:] * dt

    @property
    def velocity(self) -> Optional[np.ndarray]:
        return None if self.x is None else self.x[2:].copy()

    @property
    def pos_std(self) -> float:
        return 0.0 if self.P is None else float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))
