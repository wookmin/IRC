"""YOLO 로 사람(0)과 TV(62)를 한 번에 검출한다. 입력은 웹캠 원본 프레임 전체."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import ROOT

log = logging.getLogger(__name__)


@dataclass
class Detections:
    """각 배열은 (N, 6) = [x1, y1, x2, y2, score, class_id], 웹캠 좌표.
    person_kpts: pose 모델이면 persons 와 같은 순서의 (N, 17, 3) 키포인트, 아니면 None."""
    persons: np.ndarray
    tvs: np.ndarray
    person_kpts: Optional[np.ndarray] = None

    @staticmethod
    def empty() -> "Detections":
        z = np.zeros((0, 6), np.float32)
        return Detections(z, z.copy())


def resolve_model_path(name: str) -> str:
    """config 의 모델 경로. 없으면 Ultralytics 공식 릴리스에서 그 경로로 받는다."""
    p = Path(name)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        p.parent.mkdir(parents=True, exist_ok=True)
        log.info("모델 다운로드: %s", p.name)
        attempt_download_asset(str(p))
    return str(p)


class YoloDetector:
    def __init__(self, vcfg):
        from ultralytics import YOLO
        self.cfg = vcfg
        self.device = vcfg.device
        self._check_device()
        self.model = YOLO(resolve_model_path(vcfg.model))
        self.half = bool(vcfg.get("half", False)) and self.device == "cuda"
        self.person_cls = int(vcfg.person_class_id)
        self.tv_cls = int(vcfg.tv_class_id)
        self.min_h = float(vcfg.get("min_person_height_px", 0))
        self.is_pose = getattr(self.model, "task", "") == "pose"
        log.info("검출 모델 %s (task=%s)", vcfg.model, getattr(self.model, "task", "?"))

    def _check_device(self) -> None:
        import torch
        if self.device == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA 사용 불가 → cpu 로 대체 (매우 느림)")
            self.device = "cpu"
        if self.device == "mps" and not torch.backends.mps.is_available():
            log.warning("MPS 사용 불가 → cpu 로 대체")
            self.device = "cpu"

    def warmup(self, shape=(1080, 1920, 3), n: int = 3) -> None:
        img = np.zeros(shape, np.uint8)
        for _ in range(n):
            self.detect(img)

    def detect(self, image: np.ndarray) -> Detections:
        c = self.cfg
        res = self.model.predict(
            image, imgsz=c.imgsz, conf=min(c.person_conf, c.tv_conf),
            classes=[self.person_cls, self.tv_cls], device=self.device,
            quantize=16 if self.half else None,
            verbose=False)[0]
        data = res.boxes.data.cpu().numpy().astype(np.float32) if len(res.boxes) else np.zeros((0, 6), np.float32)
        if data.shape[1] > 6:          # 추적 id 열이 붙는 경우 대비
            data = np.concatenate([data[:, :4], data[:, -2:]], axis=1)
        kp = None
        if self.is_pose:
            kp = (res.keypoints.data.cpu().numpy().astype(np.float32) if len(data) and res.keypoints is not None
                  else np.zeros((len(data), 17, 3), np.float32))
        cls = data[:, 5].astype(int)
        keep = (cls == self.person_cls) & (data[:, 4] >= c.person_conf)
        if self.min_h > 0:
            keep &= (data[:, 3] - data[:, 1]) >= self.min_h
        persons = data[keep]
        tvs = data[(cls == self.tv_cls) & (data[:, 4] >= c.tv_conf)]
        return Detections(persons, tvs, kp[keep] if kp is not None else None)
