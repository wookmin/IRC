"""로봇 드라이버.

RobotDriver 인터페이스 (단위: rad)
    connect() / close()
    read_state() -> JointState       Sync Read 1회 (응답 대기). 명령 루프가 가끔만 부른다
    write_positions({joint: rad})    Sync Write 1회 (응답 없음, 송신만)
    set_torque(on, joints)
    read_health() -> dict            전압·온도·하드웨어 오류 (느림, 드물게)

DynamixelDriver(allow_motion=False) 는 읽기 전용이다. 쓰기 함수는 예외를 낸다.
DryRunDriver 는 모터 없이 명령을 기록·출력하고, 명령대로 움직인 것처럼 상태를 돌려준다.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Optional

from ..types import now
from .units import (ADDR, HEALTH_BLOCK, STATE_BLOCK, XM430_W350_MODEL, current_raw_to_ma, rad_to_tick,
                    signed, tick_to_rad, vel_raw_to_rad_s)

log = logging.getLogger(__name__)


class CommError(RuntimeError):
    pass


class MotionNotAllowed(RuntimeError):
    pass


@dataclass
class JointState:
    t: float
    position: dict[str, float] = field(default_factory=dict)     # rad
    velocity: dict[str, float] = field(default_factory=dict)     # rad/s
    current_ma: dict[str, float] = field(default_factory=dict)
    ticks: dict[str, int] = field(default_factory=dict)


class RobotDriver:
    name = "base"
    allow_motion = False

    def connect(self) -> None: ...
    def close(self) -> None: ...
    def read_state(self) -> JointState: raise NotImplementedError
    def write_positions(self, q: dict[str, float]) -> None: raise NotImplementedError
    def set_torque(self, on: bool, joints: Optional[list[str]] = None) -> None: raise NotImplementedError
    def read_health(self) -> dict: return {}
    def torque_status(self) -> dict[str, bool]: return {}


# ---------------------------------------------------------------- 실제 버스
class DynamixelBus:
    """DynamixelSDK 얇은 래퍼. 테스트에서는 같은 메서드를 가진 가짜 버스로 바꾼다."""

    def __init__(self, port: str, baudrate: int, protocol: float = 2.0):
        from dynamixel_sdk import PacketHandler, PortHandler
        self.port = PortHandler(port)
        self.ph = PacketHandler(protocol)
        self.baudrate = baudrate
        self.lock = threading.Lock()
        self._sr = {}

    def open(self) -> None:
        if not self.port.openPort():
            raise CommError(f"포트 열기 실패: {self.port.getPortName()}")
        if not self.port.setBaudRate(self.baudrate):
            raise CommError(f"보레이트 설정 실패: {self.baudrate}")

    def close(self) -> None:
        self.port.closePort()

    def _ok(self, res, err, what) -> None:
        from dynamixel_sdk import COMM_SUCCESS
        if res != COMM_SUCCESS:
            raise CommError(f"{what}: {self.ph.getTxRxResult(res)}")
        if err:
            log.warning("%s: 모터 오류 비트 %s", what, self.ph.getRxPacketError(err))

    def ping(self, i: int) -> int:
        with self.lock:
            model, res, err = self.ph.ping(self.port, i)
        self._ok(res, err, f"ping {i}")
        return model

    def read(self, i: int, addr: int, size: int) -> int:
        fn = {1: self.ph.read1ByteTxRx, 2: self.ph.read2ByteTxRx, 4: self.ph.read4ByteTxRx}[size]
        with self.lock:
            v, res, err = fn(self.port, i, addr)
        self._ok(res, err, f"read id{i}@{addr}")
        return v

    def write(self, i: int, addr: int, size: int, value: int) -> None:
        fn = {1: self.ph.write1ByteTxRx, 2: self.ph.write2ByteTxRx, 4: self.ph.write4ByteTxRx}[size]
        with self.lock:
            res, err = fn(self.port, i, addr, value)
        self._ok(res, err, f"write id{i}@{addr}")

    def sync_read(self, addr: int, size: int, ids: list[int]) -> dict[int, bytes]:
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead
        key = (addr, size, tuple(ids))
        g = self._sr.get(key)
        if g is None:
            g = GroupSyncRead(self.port, self.ph, addr, size)
            for i in ids:
                g.addParam(i)
            self._sr[key] = g
        with self.lock:
            res = g.txRxPacket()
        if res != COMM_SUCCESS:
            raise CommError(f"sync_read@{addr}: {self.ph.getTxRxResult(res)}")
        out = {}
        for i in ids:
            if not g.isAvailable(i, addr, size):
                raise CommError(f"sync_read@{addr}: id{i} 응답 없음")
            out[i] = bytes(g.data_dict[i][:size])
        return out

    def sync_write(self, addr: int, size: int, values: dict[int, int]) -> None:
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncWrite
        g = GroupSyncWrite(self.port, self.ph, addr, size)
        for i, v in values.items():
            v &= (1 << (8 * size)) - 1
            g.addParam(i, list(int(v).to_bytes(size, "little")))
        with self.lock:
            res = g.txPacket()                 # 송신만, 응답 대기 없음
        if res != COMM_SUCCESS:
            raise CommError(f"sync_write@{addr}: {self.ph.getTxRxResult(res)}")


class DynamixelDriver(RobotDriver):
    name = "dynamixel"

    def __init__(self, rcfg, allow_motion: bool = False, bus=None):
        self.cfg = rcfg
        self.allow_motion = allow_motion
        self.bus = bus or DynamixelBus(rcfg.port, int(rcfg.baudrate), float(rcfg.protocol))
        self.ids: dict[str, int] = {k: int(v) for k, v in rcfg.ids.items()}
        self.joints = list(rcfg.control_joints)
        self.read_ids = list(self.ids.values())
        self.info: dict = {}

    def connect(self) -> None:
        self.bus.open()
        expected = set(self.cfg.expected_operating_modes)
        for name, i in self.ids.items():
            model = self.bus.ping(i)
            mode = self.bus.read(i, *ADDR["operating_mode"])
            torque = self.bus.read(i, *ADDR["torque_enable"])
            self.info[name] = {"id": i, "model": model, "operating_mode": mode, "torque": bool(torque)}
            if model != XM430_W350_MODEL:
                log.warning("%s(id %d) 모델 %d ≠ XM430-W350", name, i, model)
            if name in self.joints and mode not in expected:
                raise CommError(f"{name}(id {i}) 동작 모드 {mode} 는 허용 목록 {sorted(expected)} 밖")
        log.info("다이나믹셀 연결: %s", self.info)

    def close(self) -> None:
        self.bus.close()

    def read_state(self) -> JointState:
        addr, size = STATE_BLOCK
        data = self.bus.sync_read(addr, size, self.read_ids)
        st = JointState(t=now())
        for name, i in self.ids.items():
            b = data[i]
            cur = signed(int.from_bytes(b[0:2], "little"), 2)
            vel = signed(int.from_bytes(b[2:6], "little"), 4)
            pos = signed(int.from_bytes(b[6:10], "little"), 4)
            st.ticks[name] = pos
            st.position[name] = tick_to_rad(pos)
            st.velocity[name] = vel_raw_to_rad_s(vel)
            st.current_ma[name] = current_raw_to_ma(cur)
        return st

    def read_health(self) -> dict:
        addr, size = HEALTH_BLOCK
        data = self.bus.sync_read(addr, size, self.read_ids)
        out = {}
        for name, i in self.ids.items():
            b = data[i]
            out[name] = {"voltage": int.from_bytes(b[0:2], "little") / 10.0, "temperature": b[2]}
        for name, i in self.ids.items():
            out[name]["hardware_error"] = self.bus.read(i, *ADDR["hardware_error"])
        return out

    def torque_status(self) -> dict[str, bool]:
        return {n: bool(self.bus.read(i, *ADDR["torque_enable"])) for n, i in self.ids.items()}

    def _require_motion(self) -> None:
        if not self.allow_motion:
            raise MotionNotAllowed("읽기 전용 드라이버: 쓰기 금지")

    def write_positions(self, q: dict[str, float]) -> None:
        self._require_motion()
        vals = {self.ids[j]: rad_to_tick(v) for j, v in q.items() if j in self.joints}
        if vals:
            self.bus.sync_write(*ADDR["goal_position"], vals)

    def set_profile(self, velocity: int, acceleration: int) -> None:
        self._require_motion()
        self.bus.sync_write(*ADDR["profile_acceleration"], {self.ids[j]: int(acceleration) for j in self.joints})
        self.bus.sync_write(*ADDR["profile_velocity"], {self.ids[j]: int(velocity) for j in self.joints})

    def set_torque(self, on: bool, joints: Optional[list[str]] = None) -> None:
        self._require_motion()
        joints = joints or self.joints
        if on:
            # 토크를 켜기 전에 목표 위치를 현재 위치로 맞춰 튀는 움직임을 막는다
            st = self.read_state()
            self.bus.sync_write(*ADDR["goal_position"], {self.ids[j]: st.ticks[j] for j in joints})
        for j in joints:
            self.bus.write(self.ids[j], *ADDR["torque_enable"], 1 if on else 0)


# ---------------------------------------------------------------- dry-run
class DryRunDriver(RobotDriver):
    """모터 없이 명령을 기록·출력한다. 상태는 '명령 위치로 바로 갔다'고 가정한다.

    initial: 시작 관절각(rad). 실제 로봇이 연결돼 있으면 읽기 전용 드라이버로 읽은 값을 넣어
    현재 자세 기준으로 명령이 어떻게 나갈지 볼 수 있다.
    """
    name = "dry-run"
    allow_motion = True    # 쓰기 호출은 허용 (실제로는 아무것도 보내지 않음)

    def __init__(self, joints: list[str], initial: Optional[dict[str, float]] = None, log_every_n: int = 50,
                 echo: bool = True):
        self.joints = joints
        self.q = {j: (initial or {}).get(j, 0.0) for j in joints}
        self.torque = {j: False for j in joints}
        self.log_every_n = log_every_n
        self.echo = echo
        self.n_writes = 0
        self.history: list[tuple[float, dict[str, float]]] = []
        self.max_history = 100000

    def connect(self) -> None:
        log.info("dry-run 드라이버: 모터에 아무것도 보내지 않음")

    def read_state(self) -> JointState:
        return JointState(t=now(), position=dict(self.q), velocity={j: 0.0 for j in self.joints},
                          ticks={j: rad_to_tick(v) for j, v in self.q.items()})

    def write_positions(self, q: dict[str, float]) -> None:
        self.q.update({j: v for j, v in q.items() if j in self.q})
        self.n_writes += 1
        if len(self.history) < self.max_history:
            self.history.append((now(), dict(q)))
        if self.echo and self.n_writes % self.log_every_n == 0:
            txt = " ".join(f"{j}={v * 57.2958:+7.2f}°({rad_to_tick(v)})" for j, v in q.items())
            log.info("[dry-run #%d] goal %s", self.n_writes, txt)

    def set_torque(self, on: bool, joints: Optional[list[str]] = None) -> None:
        for j in joints or self.joints:
            self.torque[j] = on
        log.info("[dry-run] torque %s %s", "ON" if on else "OFF", joints or self.joints)

    def torque_status(self) -> dict[str, bool]:
        return dict(self.torque)
