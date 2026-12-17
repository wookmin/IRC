"""XM430 단위 변환과 컨트롤 테이블.

외부 제어기 단위: 관절 각도 rad, 각속도 rad/s, 각가속도 rad/s^2.
모터 단위       : 위치 tick (4096/회전, 2048 = 0 rad), 속도 0.229 rpm, 가속도 214.577 rev/min^2.
"""
from __future__ import annotations

import math

TICKS_PER_REV = 4096
CENTER_TICK = 2048
RAD_PER_TICK = 2 * math.pi / TICKS_PER_REV
VEL_UNIT_RPM = 0.229
ACC_UNIT_REV_MIN2 = 214.577

# (주소, 바이트) — XM430 Protocol 2.0
ADDR = {
    "model_number": (0, 2),
    "operating_mode": (11, 1),
    "min_position_limit": (52, 4),
    "max_position_limit": (48, 4),
    "torque_enable": (64, 1),
    "led": (65, 1),
    "hardware_error": (70, 1),
    "profile_acceleration": (108, 4),
    "profile_velocity": (112, 4),
    "goal_position": (116, 4),
    "moving": (122, 1),
    "present_current": (126, 2),
    "present_velocity": (128, 4),
    "present_position": (132, 4),
    "present_voltage": (144, 2),
    "present_temperature": (146, 1),
}
STATE_BLOCK = (126, 10)          # current(2) + velocity(4) + position(4) 를 한 번에 Sync Read
HEALTH_BLOCK = (144, 3)          # voltage(2) + temperature(1)
XM430_W350_MODEL = 1020


def tick_to_rad(tick: int) -> float:
    return (tick - CENTER_TICK) * RAD_PER_TICK


def rad_to_tick(rad: float) -> int:
    return int(round(rad / RAD_PER_TICK)) + CENTER_TICK


def vel_raw_to_rad_s(raw: int) -> float:
    return raw * VEL_UNIT_RPM * 2 * math.pi / 60.0


def current_raw_to_ma(raw: int) -> float:
    return raw * 2.69


def signed(value: int, nbytes: int) -> int:
    bits = 8 * nbytes
    return value - (1 << bits) if value >= 1 << (bits - 1) else value


def deg(r: float) -> float:
    return math.degrees(r)


def rad(d: float) -> float:
    return math.radians(d)
