"""관절 명령 안전 제한.

모든 실제 구동 명령은 이 제한기를 거친다. 한 스텝에서 하는 일:
  1. 목표 각도를 관절 한계로 자른다
  2. 각속도 상한, 각가속도 상한을 적용한다 (실제 측정 dt 사용)
  3. 한계 직전에서 멈출 수 있도록 감속 거리로 속도를 더 줄인다 (v <= sqrt(2 a d))
  4. 작업공간 제한이 설정돼 있으면 위반하는 명령은 버리고 직전 명령을 유지한다
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .kinematics import forward
from .units import rad


@dataclass
class JointLimit:
    lo: float          # rad
    hi: float          # rad
    vmax: float        # rad/s
    amax: float        # rad/s^2


def motion_blockers(rcfg) -> list[str]:
    """실제 구동을 막는 이유 목록. 비어 있어야 구동 가능."""
    out = []
    if not rcfg.enable_motion:
        out.append("robot.enable_motion=false")
    for j in rcfg.control_joints:
        lim = rcfg.joint_limits_deg.get(j)
        if lim is None or len(lim) != 2 or lim[0] >= lim[1]:
            out.append(f"robot.joint_limits_deg.{j} 미설정/잘못됨")
        if rcfg.max_velocity_dps.get(j) in (None, 0):
            out.append(f"robot.max_velocity_dps.{j} 미설정")
        if rcfg.max_accel_dps2.get(j) in (None, 0):
            out.append(f"robot.max_accel_dps2.{j} 미설정")
    return out


def build_limits(rcfg, allow_missing: bool = False) -> dict[str, JointLimit]:
    """config → JointLimit. allow_missing=True 면(dry-run 전용) 빈 값을 넓은 기본값으로 채운다."""
    out = {}
    for j in rcfg.control_joints:
        lim = rcfg.joint_limits_deg.get(j)
        v = rcfg.max_velocity_dps.get(j)
        a = rcfg.max_accel_dps2.get(j)
        if lim is None or v is None or a is None:
            if not allow_missing:
                raise ValueError(f"{j} 한계 미설정: 실제 구동 불가")
            lim = lim or [-180, 180]
            v = v or 60
            a = a or 300
        out[j] = JointLimit(rad(lim[0]), rad(lim[1]), rad(v), rad(a))
    return out


class SafetyLimiter:
    """recover=True (한계 밖 복귀 모드, 명시적 플래그로만 켬):
    현재 명령이 한계 밖인 관절은 유효 한계를 [min(lo, 현재), max(hi, 현재)] 로 본다. 목표가 그 안으로 잘리므로
    더 바깥으로는 갈 수 없고, 안쪽으로 움직일수록 유효 한계가 원래 한계로 조여든다 (래칫).
    한계 밖 관절이 하나라도 있는 동안은 모든 관절 속도·가속도를 recover_scale 배로 낮춘다."""

    def __init__(self, limits: dict[str, JointLimit], workspace=None, recover: bool = False,
                 recover_scale: float = 0.3):
        self.limits = limits
        self.ws = workspace
        self.recover = recover
        self.recover_scale = recover_scale
        self.vel: dict[str, float] = {j: 0.0 for j in limits}
        self.clamp_events = 0
        self.workspace_rejects = 0

    def reset(self) -> None:
        self.vel = {j: 0.0 for j in self.limits}

    def _ws_ok(self, q: dict[str, float]) -> bool:
        if self.ws is None or not all(k in q for k in ("joint1", "joint2", "joint3", "joint4")):
            return True
        p = forward(q)
        if self.ws.get("min_z_m") is not None and p[2] < self.ws.min_z_m:
            return False
        if self.ws.get("max_reach_m") is not None and math.hypot(p[0], p[1]) > self.ws.max_reach_m:
            return False
        return True

    @staticmethod
    def _brake_v(dist: float, a: float, dt: float) -> float:
        """dt 마다 a*dt 씩 감속해 정확히 dist 안에 멈출 수 있는 최대 속도.
        연속식 sqrt(2ad) 를 쓰면 마지막 스텝에서 속도가 한 번에 0 이 되며 가속도 상한을 넘는다.
        감속 중 이동 거리 ≈ v^2/(2a) + v*dt/2 = dist 를 v 에 대해 푼 값."""
        return a * (-dt / 2 + math.sqrt(dt * dt / 4 + 2 * dist / a))

    def step(self, current: dict[str, float], target: dict[str, float], dt: float) -> dict[str, float]:
        """current(직전 명령) → target 방향으로 dt 동안 갈 수 있는 다음 명령."""
        dt = max(min(dt, 0.05), 1e-4)       # 루프가 멈췄다 돌아와도 한 번에 크게 뛰지 않게
        nxt = {}
        outside = self.recover and any(not (lim.lo <= current[j] <= lim.hi) for j, lim in self.limits.items())
        scale = self.recover_scale if outside else 1.0
        for j, lim in self.limits.items():
            c = current[j]
            lo, hi = (min(lim.lo, c), max(lim.hi, c)) if self.recover else (lim.lo, lim.hi)
            vmax, amax = lim.vmax * scale, lim.amax * scale
            tgt = target.get(j, c)
            t_cl = min(max(tgt, lo), hi)
            if t_cl != tgt:
                self.clamp_events += 1
            err = t_cl - c
            # 목표에 정확히 서도록 남은 거리로 속도 상한 (이산 시간 감속 프로파일)
            v_des = math.copysign(min(vmax, self._brake_v(abs(err), amax, dt)), err)
            # 관절 한계까지 남은 거리로도 제한
            room = (hi - c) if v_des > 0 else (c - lo)
            v_des = math.copysign(min(abs(v_des), self._brake_v(max(room, 0.0), amax, dt)), v_des)
            v_prev = self.vel[j]
            dv = max(-amax * dt, min(amax * dt, v_des - v_prev))
            v = v_prev + dv
            step = v * dt
            if abs(step) > abs(err):          # 목표를 넘어가지 않게
                step, v = err, 0.0 if abs(err) < 1e-6 else err / dt
            nxt[j] = min(max(c + step, lo), hi)
            self.vel[j] = v
        if not self._ws_ok({**current, **nxt}):
            self.workspace_rejects += 1
            self.reset()
            return dict(current)
        return nxt

    @staticmethod
    def clamp_position(q: dict[str, float], limits: dict[str, JointLimit]) -> dict[str, float]:
        return {j: min(max(v, limits[j].lo), limits[j].hi) if j in limits else v for j, v in q.items()}


def out_of_limits(position: dict[str, float], limits: dict[str, JointLimit], tol_deg: float = 0.5) -> list[str]:
    """한계 밖에 있는 관절 설명 목록. 이 상태에서 시작하면 제한기가 팔을 한계 안으로 끌고 가므로
    (사용자가 의도하지 않은 움직임) 구동 시작을 거부하는 데 쓴다."""
    tol = rad(tol_deg)
    out = []
    for j, lim in limits.items():
        q = position.get(j)
        if q is not None and not (lim.lo - tol <= q <= lim.hi + tol):
            out.append(f"{j}={math.degrees(q):+.1f}° (한계 [{math.degrees(lim.lo):+.1f}, {math.degrees(lim.hi):+.1f}])")
    return out


def workspace_cfg(rcfg) -> Optional[dict]:
    ws = rcfg.get("workspace")
    if ws is None or (ws.get("min_z_m") is None and ws.get("max_reach_m") is None):
        return None
    return ws
