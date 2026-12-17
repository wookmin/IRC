"""Dynamixel 버스 스캔 (읽기 전용).

토크를 켜거나 목표 위치를 쓰지 않는다. ping과 레지스터 읽기만 한다.
사용: python scripts/scan_dynamixel.py [--port /dev/ttyUSB0]
"""
import argparse
import sys

from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler

BAUDS = [1_000_000, 57_600, 115_200, 2_000_000, 3_000_000, 4_000_000, 9_600]

# X 시리즈(Protocol 2.0) 컨트롤 테이블: (주소, 바이트 수, 이름)
X_REGS = [
    (0, 2, "model_number"),
    (6, 1, "firmware"),
    (8, 1, "baud_index"),
    (9, 1, "return_delay(x2us)"),
    (10, 1, "drive_mode"),
    (11, 1, "operating_mode"),
    (31, 1, "temp_limit"),
    (48, 4, "max_pos_limit"),
    (52, 4, "min_pos_limit"),
    (44, 4, "velocity_limit"),
    (63, 1, "shutdown"),
    (64, 1, "torque_enable"),
    (70, 1, "hw_error"),
    (108, 4, "profile_accel"),
    (112, 4, "profile_vel"),
    (132, 4, "present_pos"),
    (144, 2, "voltage(x0.1V)"),
    (146, 1, "temperature"),
]
MODEL_NAMES = {1060: "XL430-W250", 1020: "XM430-W350", 1030: "XM430-W210",
               1120: "XM540-W270", 1000: "XH430-W350", 1010: "XH430-W210"}
OP_MODES = {0: "current", 1: "velocity", 3: "position", 4: "ext_position",
            5: "current_based_pos", 16: "pwm"}


def read(ph, port, dxl_id, addr, size):
    fn = {1: ph.read1ByteTxRx, 2: ph.read2ByteTxRx, 4: ph.read4ByteTxRx}[size]
    val, res, err = fn(port, dxl_id, addr)
    if res != COMM_SUCCESS:
        return None
    if size == 4 and val >= 2**31:
        val -= 2**32
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0")
    args = ap.parse_args()

    port = PortHandler(args.port)
    if not port.openPort():
        sys.exit(f"포트 열기 실패: {args.port}")
    found_any = False
    try:
        for proto in (2.0, 1.0):
            ph = PacketHandler(proto)
            for baud in BAUDS:
                port.setBaudRate(baud)
                if proto == 2.0:
                    data, res = ph.broadcastPing(port)
                    ids = sorted(data.keys()) if res == COMM_SUCCESS else []
                else:
                    ids = [i for i in range(0, 32)
                           if ph.ping(port, i)[1] == COMM_SUCCESS]
                if not ids:
                    continue
                found_any = True
                print(f"\n=== protocol {proto}, baud {baud}: IDs {ids}")
                if proto != 2.0:
                    continue
                for i in ids:
                    vals = {name: read(ph, port, i, a, s) for a, s, name in X_REGS}
                    m = vals["model_number"]
                    vals["model_number"] = f"{m} ({MODEL_NAMES.get(m, '?')})"
                    om = vals["operating_mode"]
                    vals["operating_mode"] = f"{om} ({OP_MODES.get(om, '?')})"
                    print(f"  ID {i}: " + ", ".join(f"{k}={v}" for k, v in vals.items()))
            if found_any:
                break  # 2.0에서 찾았으면 1.0 스캔은 생략
    finally:
        port.closePort()
    if not found_any:
        print("응답하는 모터 없음: 전원(12V), 케이블, U2D2 스위치(TTL)를 확인하세요.")


if __name__ == "__main__":
    main()
