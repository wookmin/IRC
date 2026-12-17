"""팬·틸트 시각 서보.

지연 보정 방식 (절대 목표각)
  사진이 찍힌 시각 t_img 의 관절 자세 q(t_img) 에 그 사진에서 잰 머리 각도 오차를 더하면
  '머리가 있는 방향의 관절각' θ = q(t_img) + 오차 를 얻는다. 카메라가 그 뒤에 얼마나 움직였든 상관없으므로
  비전 지연(사진 → 결과 약 100ms) 때문에 같은 오차를 두 번 보정해 출렁이는 문제가 없다.
  θ 를 축별 알파-베타 필터로 걸러 각속도를 얻고, 지금 + lead_s 시점으로 앞당겨 예측한 값을 목표로 보낸다.
  속도·가속도·관절 한계는 모터 루프의 SafetyLimiter 가 따로 강제한다.

데드밴드(히스테리시스): 서 있는 동안 목표와 예측 차이가 deadband_out_deg 를 넘을 때만 움직이기 시작하고,
  실제 자세가 목표의 deadband_in_deg 안에 들어오면 다시 멈춘다. 사람의 작은 흔들림에 팔이 떨지 않게 한다.

부호: servo.pan_dir / tilt_dir (6단계 보정). 화면 오른쪽(+x) 오차 → joint1 += pan_dir · 각도.
  카메라가 θp 만큼 숙거나 들려 있으면 팬 한 각도당 화면 이동이 cos θp 배로 줄어들므로 오차를 cos θp 로 나눈다.
카메라 롤(보정값 ±1° 수준)은 보정하지 않는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ..vision.camera_model import PinholeModel


class AlphaBeta:
    """1차원 등속 필터 (각도, rad)."""

    def __init__(self, alpha: float, beta: float, max_rate: float, reset_jump: float):
        self.a, self.b = alpha, beta
        self.max_rate = max_rate
        self.reset_jump = reset_jump
        self.x: Optional[float] = None
        self.v = 0.0
        self.t = 0.0

    def reset(self) -> None:
        self.x = None
        self.v = 0.0

    def update(self, z: float, t: float) -> None:
        if self.x is None:
            self.x, self.v, self.t = z, 0.0, t
            return
        dt = t - self.t
        if dt <= 0:
            return
        xp = self.x + self.v * dt
        r = z - xp
        if abs(r) > self.reset_jump:            # 다른 사람으로 바뀌었거나 큰 점프 → 속도 버림
            self.x, self.v, self.t = z, 0.0, t
            return
        self.x = xp + self.a * r
        self.v = max(-self.max_rate, min(self.max_rate, self.v + self.b * r / dt))
        self.t = t

    def predict(self, t: float, max_horizon: float = 0.3) -> Optional[float]:
        if self.x is None:
            return None
        return self.x + self.v * min(max(t - self.t, 0.0), max_horizon)


@dataclass
class ServoDebug:
    err_x_deg: float = 0.0          # 사진 기준 머리 각도 오차 (오른쪽 +)
    err_y_deg: float = 0.0          # (위 +)
    world_pan_deg: float = 0.0      # 머리 방향 joint1 각
    world_tilt_deg: float = 0.0     # 머리 방향 피치 관절 합 (joint2+3+4, 검증 전에는 joint4)
    moving: bool = False
    height_active: bool = False     # 높이 보조가 손목을 옮기는 중
    height_dz_cm: float = 0.0       # 작업 자세 대비 손목 높이 변화


class PanTiltServo:
    """팬(joint1) + 피치(joint2+3+4 합) 시각 서보, 선택적으로 높이 보조(joint2·3).

    피치 축: 세 피치 관절은 같은 축 방향이라 카메라 피치는 tilt_dir·(q2+q3+q4) 로 정해진다
    (6단계 verify-pitch 로 실측 확인해야 함 → servo.pitch_joints_verified). 서보는 '피치 합' T 를 목표로 삼고
    joint4 = T − q2 − q3 로 푼다. 그래서 j2·j3 가 움직여도 카메라 방향은 유지된다.

    높이 보조: 얼굴을 보려고 카메라가 작업 자세보다 deadband_out 이상 들리면(숙이면) 손목을 천천히 올린다(내린다).
    카메라가 올라가면 얼굴이 화면 아래로 가고 피치 서보가 다시 숙이므로, 카메라가 얼굴 높이에 가까워질 때까지
    자연스럽게 수렴한다. 손목의 수평 거리는 작업 자세 그대로, 높이는 up_m/down_m 와 관절 한계·도달 범위 안.
    """

    def __init__(self, scfg, cam: PinholeModel, ready: dict[str, float],
                 pan_joint: str = "joint1", tilt_joint: str = "joint4", limits: Optional[dict] = None):
        if scfg.pan_dir not in (1, -1) or scfg.tilt_dir not in (1, -1):
            raise ValueError("servo.pan_dir / tilt_dir 가 없음: 6단계 calibrate 를 먼저 실행")
        self.cfg = scfg
        self.cam = cam
        self.pj, self.tj = pan_joint, tilt_joint
        self.ready = dict(ready)
        self.limits = limits or {}
        self.pan_dir, self.tilt_dir = int(scfg.pan_dir), int(scfg.tilt_dir)
        self.calib_pitch = math.radians(scfg.get("calib_pitch_deg") or 0.0)
        # 피치 관절 합을 쓸지: j2·j3 부호가 실측으로 확인됐을 때만
        self.use_sum = bool(scfg.get("pitch_joints_verified")) and all(j in ready for j in ("joint2", "joint3"))
        self.pitch_joints = ("joint2", "joint3", tilt_joint) if self.use_sum else (tilt_joint,)
        hc = scfg.get("height") or {}
        self.hc = hc
        self.height_on = self.use_sum and bool(hc.get("enabled"))
        r = math.radians
        self.S_ready = self.S(ready)
        self.pan_range = (ready[pan_joint] - r(scfg.pan_range_deg), ready[pan_joint] + r(scfg.pan_range_deg))
        self.tilt_range = (self.S_ready - r(scfg.tilt_range_deg), self.S_ready + r(scfg.tilt_range_deg))
        mk = lambda: AlphaBeta(scfg.alpha, scfg.beta, r(scfg.max_target_rate_dps), r(scfg.reset_jump_deg))  # noqa: E731
        self.f_pan, self.f_tilt = mk(), mk()
        self.aim = (float(scfg.aim_x) * cam.w, float(scfg.aim_y) * cam.h)
        self.goal: Optional[dict[str, float]] = None
        self.goal_T: Optional[float] = None
        self.moving = False
        self.dbg = ServoDebug()
        self.h_active = False
        self._t_last: Optional[float] = None
        if self.height_on:
            from ..robot.kinematics import elbow_sign, wrist_rz
            self.r_ready, self.z_ready = wrist_rz(ready)
            self.elbow = elbow_sign(ready)
            self.z_goal = self.z_ready
            self.z_lo, self.z_hi = self.height_range(float(hc.get("down_m", 0.1)), float(hc.get("up_m", 0.08)))
            if self.z_hi - self.z_lo < float(hc.get("min_range_m", 0.03)):
                self.height_on = False           # 작업 자세에서 높이를 옮길 여유가 없음 (팔이 거의 다 펴졌거나 joint4 가 한계 근처)

    def height_range(self, down: float, up: float, step: float = 0.002) -> tuple[float, float]:
        """작업 자세에서 손목을 위아래로 옮길 수 있는 연속 범위 (관절 한계, 도달 범위, 카메라를 작업 자세 피치로
        둘 때의 joint4 한계를 모두 만족). 반환: (z_lo, z_hi)."""
        q2, q3 = self.ready["joint2"], self.ready["joint3"]
        lo = hi = self.z_ready
        for sgn, lim in ((-1, down), (1, up)):
            a, b = q2, q3
            k = 1
            while k * step <= lim + 1e-9:
                z = self.z_ready + sgn * k * step
                sol = self._ik(z, a, b, self.S_ready)
                if sol is None or max(abs(sol[0] - a), abs(sol[1] - b)) > math.radians(15):
                    break
                a, b = sol
                if sgn < 0:
                    lo = z
                else:
                    hi = z
                k += 1
        return lo, hi

    # ------------------------------------------------------------ 기하
    def S(self, q: dict[str, float]) -> float:
        """피치 관절 합 (rad). 카메라 피치 = calib + tilt_dir·(S − S_ready)."""
        return sum(q[j] for j in self.pitch_joints)

    def pitch(self, q: dict[str, float]) -> float:
        return self.calib_pitch + self.tilt_dir * (self.S(q) - self.S_ready)

    def _clamp(self, j: str, v: float, margin: float = math.radians(1.0)) -> float:
        lim = self.limits.get(j)
        if lim is None:
            return v
        return min(max(v, lim.lo + margin), lim.hi - margin)

    def _ik(self, z: float, q2: float, q3: float, T: Optional[float] = None):
        """손목을 (r_ready, z) 에 두는 해 중 관절 한계 안이고 지금(q2,q3)과 가장 가까운 것.
        T(피치 관절 합)를 주면 그때 필요한 joint4 = T − q2 − q3 도 한계 안이어야 한다
        (높이를 옮기느라 joint4 가 한계에 닿으면 카메라를 얼굴로 돌릴 수 없게 되므로)."""
        from ..robot.kinematics import ik_wrist
        best = None
        for sg in (self.elbow,):              # 작업 자세와 같은 팔꿈치 쪽만 (특이점을 건너 반대쪽으로 튀지 않게)
            sol = ik_wrist(self.r_ready, z, sg, max_ratio=0.9999)   # 거의 편 작업 자세에서도 내려갈 수 있게
            if sol is None:
                continue
            if any(self._clamp(j, v) != v for j, v in zip(("joint2", "joint3"), sol)):
                continue
            if T is not None:
                q4 = T - sol[0] - sol[1]
                if self._clamp(self.tj, q4, math.radians(3.0)) != q4:
                    continue
            d = max(abs(sol[0] - q2), abs(sol[1] - q3))
            if best is None or d < best[0]:
                best = (d, sol)
        return None if best is None else best[1]

    # ------------------------------------------------------------ 측정 / 명령
    def reset(self) -> None:
        self.f_pan.reset()
        self.f_tilt.reset()
        self.moving = False
        self.h_active = False

    def measure(self, head_xy, t_img: float, q_img: dict[str, float]) -> None:
        """head_xy: 머리 픽셀 위치, t_img: 사진이 찍힌 시각, q_img: 그때의 관절 자세."""
        ax_aim, ay_aim = self.cam.angles(*self.aim)
        ax, ay = self.cam.angles(*head_xy)
        ex, ey = ax - ax_aim, ay - ay_aim
        c = max(math.cos(self.pitch(q_img)), 0.5)
        pan_w = q_img[self.pj] + self.pan_dir * ex / c
        tilt_w = self.S(q_img) + self.tilt_dir * ey
        self.f_pan.update(pan_w, t_img)
        self.f_tilt.update(tilt_w, t_img)
        self.dbg.err_x_deg, self.dbg.err_y_deg = math.degrees(ex), math.degrees(ey)
        self.dbg.world_pan_deg, self.dbg.world_tilt_deg = math.degrees(pan_w), math.degrees(tilt_w)

    def _init_goal(self, q_now: dict[str, float], base: dict[str, float]) -> None:
        g = dict(base)
        g[self.pj], g[self.tj] = q_now[self.pj], q_now[self.tj]
        self.set_goal(g)

    def _height_step(self, tp: float, dt: float) -> None:
        """피치가 작업 자세에서 벗어난 만큼 손목 높이 목표를 천천히 옮긴다."""
        from ..robot.kinematics import forward
        hc = self.hc
        dev = math.degrees(self.tilt_dir * (tp - self.S_ready))     # + = 작업 자세보다 위를 봄
        if abs(dev) > float(hc.get("deadband_out_deg", 6.0)):
            self.h_active = True
        elif abs(dev) < float(hc.get("deadband_in_deg", 2.0)):
            self.h_active = False
        if not self.h_active or dt <= 0:
            return
        vz = max(-float(hc.max_speed_mps), min(float(hc.max_speed_mps), float(hc.gain) * dev))
        q2, q3 = self.goal["joint2"], self.goal["joint3"]
        z_new = min(max(self.z_goal + vz * dt, self.z_lo), self.z_hi)
        if abs(z_new - self.z_goal) < 1e-6:
            return
        sol = self._ik(z_new, q2, q3, tp)
        if sol is None:                       # 도달 범위·관절 한계 끝: 더 가지 않음
            return
        step = max(abs(sol[0] - q2), abs(sol[1] - q3))
        cap = math.radians(float(hc.get("max_joint_dps", 12))) * dt
        if step > cap:                        # 특이점 근처: 관절 속도 상한에 맞춰 덜 감
            k = cap / step
            sol = (q2 + k * (sol[0] - q2), q3 + k * (sol[1] - q3))
            qq = dict(self.goal)
            qq["joint2"], qq["joint3"] = sol
            p = forward(qq, tool_len=0.0)
            z_new = float(p[2])
        self.goal["joint2"], self.goal["joint3"] = sol
        self.z_goal = z_new

    def command(self, t_now: float, q_now: dict[str, float], base: dict[str, float]) -> Optional[dict[str, float]]:
        """지금 보낼 목표 관절각. base: 서보가 다루지 않는 관절 값(작업 자세). 측정이 없으면 None."""
        lead = float(self.cfg.lead_s)
        pp = self.f_pan.predict(t_now + lead)
        tp = self.f_tilt.predict(t_now + lead)
        dt = 0.0 if self._t_last is None else min(max(t_now - self._t_last, 0.0), 0.1)
        self._t_last = t_now
        if pp is None or tp is None:
            return None
        pp = self._clamp(self.pj, min(max(pp, self.pan_range[0]), self.pan_range[1]))
        tp = min(max(tp, self.tilt_range[0]), self.tilt_range[1])
        if self.goal is None or self.goal_T is None:
            self._init_goal(q_now, base)
        d_out = math.radians(self.cfg.deadband_out_deg)
        d_in = math.radians(self.cfg.deadband_in_deg)
        off_goal = max(abs(pp - self.goal[self.pj]), abs(tp - self.goal_T))
        if self.moving:
            self.goal[self.pj], self.goal_T = pp, tp
        elif off_goal > d_out:
            self.moving = True
            self.goal[self.pj], self.goal_T = pp, tp
        if self.height_on:
            self._height_step(tp, dt)
        rest = sum(self.goal[j] for j in self.pitch_joints if j != self.tj)
        self.goal[self.tj] = self._clamp(self.tj, self.goal_T - rest)
        if self.moving:
            near = max(abs(q_now[self.pj] - self.goal[self.pj]), abs(q_now[self.tj] - self.goal[self.tj]))
            if near < d_in and abs(self.f_pan.v) < math.radians(3) and abs(self.f_tilt.v) < math.radians(3):
                self.moving = False
        self.dbg.moving = self.moving
        self.dbg.height_active = self.h_active
        if self.height_on:
            self.dbg.height_dz_cm = 100 * (self.z_goal - self.z_ready)
        out = dict(base)
        for j, v in self.goal.items():
            out[j] = v
        return out

    def hold(self, q_now: dict[str, float], base: dict[str, float]) -> dict[str, float]:
        """측정이 없을 때: 마지막 목표 유지 (없으면 현재 자세)."""
        if self.goal is None:
            self._init_goal(q_now, base)
        self.moving = False
        self.h_active = False
        return dict(self.goal)

    def set_goal(self, q: dict[str, float]) -> None:
        self.goal = dict(q)
        self.goal_T = self.S(self.goal) if all(j in self.goal for j in self.pitch_joints) else None
        self.moving = False
        if self.height_on and "joint2" in q and "joint3" in q:
            from ..robot.kinematics import wrist_rz
            self.z_goal = wrist_rz(self.goal)[1]


def ego_shift_px(q_prev: dict[str, float], q_cur: dict[str, float], cam: PinholeModel, pan_dir: int,
                 tilt_dir: int, pitch: float = 0.0, pan_joint: str = "joint1",
                 tilt_joint: str = "joint4", pitch_joints: tuple = ()) -> tuple[float, float]:
    """두 사진 사이 관절 변화로 생기는 화면 중앙 배경 이동 (px). 6단계 보정과 같은 모델:
    joint1 +Δ → dx = -f·cosθ·Δ·pan_dir, joint4 +Δ → dy = +f·Δ·tilt_dir (실측 3° → 80px 와 일치)."""
    d1 = q_cur[pan_joint] - q_prev[pan_joint]
    pj = pitch_joints or (tilt_joint,)           # 피치 관절 합 변화 (j2·j3 검증 후 포함)
    d4 = sum(q_cur[j] - q_prev[j] for j in pj)
    c = max(math.cos(pitch), 0.5)
    return -cam.f * c * d1 * pan_dir, cam.f * d4 * tilt_dir
