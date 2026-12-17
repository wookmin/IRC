"""실행 환경 기록 (패키지 버전, OS, GPU, 카메라·시리얼 장치)."""
from __future__ import annotations

import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PACKAGES = ["numpy", "opencv-python", "opencv-contrib-python", "pyyaml", "pytest",
            "dynamixel-sdk", "torch", "torchvision", "ultralytics", "boxmot", "lap", "scipy"]


def _run(cmd: list[str]) -> str:
    if shutil.which(cmd[0]) is None:
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception as e:  # noqa: BLE001 - 환경 기록은 실패해도 계속
        return f"error: {e}"


def collect() -> dict:
    pk = {}
    for p in PACKAGES:
        try:
            pk[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    info = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": pk,
        "gpu": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                     "--format=csv,noheader"]),
        "serial_ports": sorted(str(p) for p in Path("/dev").glob("ttyUSB*"))
        + sorted(str(p) for p in Path("/dev").glob("tty.usbserial*")),
        "video_devices": sorted(str(p) for p in Path("/dev").glob("video*")),
    }
    try:
        import cv2
        bi = cv2.getBuildInformation()
        start = bi.find("Video I/O:")
        info["opencv_video_io"] = bi[start:bi.find("\n\n", start)].strip() if start >= 0 else ""
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        info["torch_cuda"] = torch.cuda.is_available()
        info["torch_mps"] = bool(getattr(torch.backends, "mps", None)
                                 and torch.backends.mps.is_available())
    except ImportError:
        pass
    return info


def write_json(path: Path) -> dict:
    info = collect()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def write_markdown(path: Path) -> None:
    i = collect()
    lines = [f"# 실행 환경 ({i['time']})", "",
             f"- Python {i['python']} (`{i['executable']}`)",
             f"- {i['platform']} / {i['machine']}",
             f"- GPU: {i['gpu'] or '없음'}",
             f"- 시리얼: {', '.join(i['serial_ports']) or '없음'}",
             f"- 비디오: {', '.join(i['video_devices']) or '없음'}", "",
             "| 패키지 | 버전 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in i["packages"].items()]
    if i.get("opencv_video_io"):
        lines += ["", "```", i["opencv_video_io"], "```"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
