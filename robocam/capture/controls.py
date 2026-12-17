"""카메라 제어(노출, 화이트밸런스, 초점 등) 적용과 검증.

카메라마다, OS 마다 지원하는 설정이 다르고 OpenCV 는 미지원 설정을 조용히 무시하는 경우가 많다.
그래서 값을 쓴 뒤 반드시 다시 읽어 결과를 ok / mismatch / unsupported / error 로 보고한다.

백엔드
  V4l2CtlBackend   : Linux. v4l2-ctl 로 직접 제어 (가장 신뢰할 수 있음)
  OpenCVPropBackend: 그 외(macOS 등). cv2.CAP_PROP_* 로 시도. AVFoundation 은 대부분 미지원
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Optional

import cv2

log = logging.getLogger(__name__)


@dataclass
class ControlResult:
    name: str
    requested: Any
    actual: Any
    status: str          # ok | mismatch | unsupported | error | skipped
    backend: str
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ControlInfo:
    name: str
    type: str
    minimum: Optional[int] = None
    maximum: Optional[int] = None
    value: Optional[int] = None
    inactive: bool = False


class ControlBackend:
    name = "base"

    def available(self) -> dict[str, ControlInfo]:
        return {}

    def get(self, name: str) -> Optional[int]:
        raise NotImplementedError

    def set(self, name: str, value: int) -> Optional[str]:
        """성공이면 None, 실패면 오류 문자열."""
        raise NotImplementedError


_CTRL_RE = re.compile(
    r"^\s*(?P<name>\w+)\s+0x[0-9a-f]+\s+\((?P<type>\w+)\)\s*:\s*(?P<rest>.*)$")


class V4l2CtlBackend(ControlBackend):
    name = "v4l2-ctl"

    def __init__(self, device: str):
        self.device = device

    @staticmethod
    def supported() -> bool:
        return shutil.which("v4l2-ctl") is not None

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["v4l2-ctl", "-d", self.device, *args],
                              capture_output=True, text=True, timeout=5)

    def available(self) -> dict[str, ControlInfo]:
        r = self._run("--list-ctrls")
        out: dict[str, ControlInfo] = {}
        for line in r.stdout.splitlines():
            m = _CTRL_RE.match(line)
            if not m:
                continue
            rest = m.group("rest")
            kv = dict(re.findall(r"(\w+)=(-?\d+)", rest))
            out[m.group("name")] = ControlInfo(
                name=m.group("name"), type=m.group("type"),
                minimum=int(kv["min"]) if "min" in kv else None,
                maximum=int(kv["max"]) if "max" in kv else None,
                value=int(kv["value"]) if "value" in kv else None,
                inactive="inactive" in rest)
        return out

    def get(self, name: str) -> Optional[int]:
        r = self._run(f"--get-ctrl={name}")
        m = re.search(r":\s*(-?\d+)", r.stdout)
        return int(m.group(1)) if (r.returncode == 0 and m) else None

    def set(self, name: str, value: int) -> Optional[str]:
        r = self._run(f"--set-ctrl={name}={int(value)}")
        if r.returncode != 0:
            return (r.stderr or r.stdout).strip() or f"exit {r.returncode}"
        return None


# V4L2 이름 → OpenCV 속성. macOS 에서 쓴다. 값 의미가 백엔드마다 다를 수 있어 readback 으로 확인한다.
_CV_PROPS = {
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "exposure_time_absolute": cv2.CAP_PROP_EXPOSURE,
    "white_balance_automatic": cv2.CAP_PROP_AUTO_WB,
    "white_balance_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "focus_automatic_continuous": cv2.CAP_PROP_AUTOFOCUS,
    "focus_absolute": cv2.CAP_PROP_FOCUS,
    "gain": cv2.CAP_PROP_GAIN,
    "brightness": cv2.CAP_PROP_BRIGHTNESS,
    "contrast": cv2.CAP_PROP_CONTRAST,
    "saturation": cv2.CAP_PROP_SATURATION,
    "sharpness": cv2.CAP_PROP_SHARPNESS,
}


class OpenCVPropBackend(ControlBackend):
    name = "opencv-prop"

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap

    def available(self) -> dict[str, ControlInfo]:
        return {n: ControlInfo(name=n, type="unknown", value=self.get(n)) for n in _CV_PROPS}

    def get(self, name: str) -> Optional[int]:
        prop = _CV_PROPS.get(name)
        if prop is None:
            return None
        v = self.cap.get(prop)
        # OpenCV 는 미지원 속성에 0 또는 -1 을 돌려주는 경우가 많아 단독으로는 판정 불가
        return None if v == -1 else v

    def set(self, name: str, value: int) -> Optional[str]:
        prop = _CV_PROPS.get(name)
        if prop is None:
            return "OpenCV 속성 매핑 없음"
        return None if self.cap.set(prop, value) else "cap.set() 이 False 반환"


def _order(controls: dict) -> list[str]:
    """auto 스위치를 먼저 바꿔야 수동 값이 적용된다 (auto 가 켜져 있으면 수동 값은 inactive)."""
    def prio(k: str) -> int:
        return 0 if ("auto" in k or k == "power_line_frequency") else 1
    return sorted(controls, key=prio)


def apply_controls(backend: ControlBackend, controls: dict) -> list[ControlResult]:
    results: list[ControlResult] = []
    avail = backend.available()
    for name in _order(controls):
        want = controls[name]
        if want is None:
            results.append(ControlResult(name, None, None, "skipped", backend.name))
            continue
        if avail and name not in avail:
            results.append(ControlResult(name, want, None, "unsupported", backend.name,
                                         "카메라가 이 제어를 노출하지 않음"))
            continue
        info = avail.get(name)
        if info and info.minimum is not None and info.maximum is not None:
            if not (info.minimum <= want <= info.maximum):
                results.append(ControlResult(name, want, info.value, "error", backend.name,
                                             f"범위 밖 [{info.minimum}, {info.maximum}]"))
                continue
        err = backend.set(name, want)
        actual = backend.get(name)
        if err:
            status, note = "error", err
        elif actual is None:
            status, note = "unsupported", "값을 다시 읽을 수 없음"
        elif abs(float(actual) - float(want)) > 1e-6:
            status, note = "mismatch", "쓴 값과 읽은 값이 다름 (미지원이거나 의미가 다른 단위)"
        else:
            status, note = "ok", ""
        results.append(ControlResult(name, want, actual, status, backend.name, note))
    for r in results:
        if r.status in ("unsupported", "error", "mismatch"):
            log.warning("카메라 제어 %s=%s → %s (%s) %s", r.name, r.requested, r.status,
                        r.actual, r.note)
    return results


def format_results(results: list[ControlResult]) -> str:
    rows = [f"{'control':<30}{'want':>8}{'actual':>10}  status"]
    for r in results:
        rows.append(f"{r.name:<30}{str(r.requested):>8}{str(r.actual):>10}  {r.status}"
                    + (f"  ({r.note})" if r.note else ""))
    return "\n".join(rows)
