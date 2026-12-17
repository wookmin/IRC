"""사람 외형 특징 추출기. 교체 가능하도록 같은 인터페이스를 따른다.

    ext.name                    : 특징 이름 (갤러리·점수 설정의 키)
    ext.extract(image, boxes)   : (N, D) float32, 행마다 L2 정규화. 유사도 = 내적
    ext.similarity(q, g)        : (N, M) 유사도 행렬

모든 특징은 '내적 = 유사도' 가 되도록 저장한다.
  reid : 코사인 유사도 (-1..1, 실제로는 대략 0..1)
  hsv  : sqrt(정규화 히스토그램) 을 저장하면 내적이 Bhattacharyya 계수 (0..1)
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np

from ..config import ROOT

log = logging.getLogger(__name__)


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def clip_boxes(boxes: np.ndarray, shape) -> np.ndarray:
    h, w = shape[:2]
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w - 1)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h - 1)
    return b


class FeatureExtractor(ABC):
    name = "base"
    dim = 0

    @abstractmethod
    def extract(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray: ...

    def similarity(self, q: np.ndarray, g: np.ndarray) -> np.ndarray:
        if len(q) == 0 or len(g) == 0:
            return np.zeros((len(q), len(g)), np.float32)
        return q @ g.T


class HsvExtractor(FeatureExtractor):
    """상체·하체를 나눈 H-S 히스토그램. 머리(상단 15%)와 발(하단 10%)은 배경이 섞여 뺀다.
    같은 의상이면 변별력이 거의 없지만, ReID 가 헷갈리는 색 차이(상의 색 등)를 보완한다.
    """
    name = "hsv"

    def __init__(self, h_bins: int = 16, s_bins: int = 8, v_min: int = 30):
        self.h_bins, self.s_bins, self.v_min = h_bins, s_bins, v_min
        self.dim = 2 * h_bins * s_bins

    def _part(self, hsv: np.ndarray) -> np.ndarray:
        if hsv.size == 0:
            return np.zeros(self.h_bins * self.s_bins, np.float32)
        mask = (hsv[..., 2] >= self.v_min).astype(np.uint8)    # 너무 어두운 픽셀은 색 정보가 없음
        h = cv2.calcHist([hsv], [0, 1], mask, [self.h_bins, self.s_bins], [0, 180, 0, 256]).ravel()
        s = h.sum()
        return np.sqrt(h / s) if s > 0 else h

    def extract(self, image, boxes):
        out = []
        for x1, y1, x2, y2 in clip_boxes(boxes, image.shape).astype(int):
            hh = y2 - y1
            ww = x2 - x1
            # 박스 가장자리 배경을 줄이려 가로 가운데 70% 만
            cx1, cx2 = x1 + int(0.15 * ww), x2 - int(0.15 * ww)
            up = image[y1 + int(0.15 * hh): y1 + int(0.5 * hh), cx1:cx2]
            lo = image[y1 + int(0.5 * hh): y2 - int(0.1 * hh), cx1:cx2]
            f = [self._part(cv2.cvtColor(p, cv2.COLOR_BGR2HSV)) if p.size else
                 np.zeros(self.h_bins * self.s_bins, np.float32) for p in (up, lo)]
            out.append(np.concatenate(f))
        if not out:
            return np.zeros((0, self.dim), np.float32)
        # 상·하 각각 단위 길이였으므로 /sqrt(2) 면 전체 내적 = 두 부분 Bhattacharyya 계수의 평균
        return (np.asarray(out, np.float32) / np.sqrt(2)).astype(np.float32)


class ReidExtractor(FeatureExtractor):
    """Ultralytics ReID 모델 (yolo26*-reid.onnx 등). 박스 크롭을 정사각으로 맞춰 임베딩한다."""
    name = "reid"

    def __init__(self, model: str = "models/yolo26s-reid.onnx", device: str = "cuda", fp16: bool = True):
        from pathlib import Path

        from ultralytics.trackers.utils.reid import ReID
        p = Path(model)
        if not p.is_absolute():
            p = ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        self.model_path = str(p)
        self._reid = ReID(self.model_path, device=device, fp16=fp16)
        self.dim = 0

    def warmup(self, max_batch: int = 12) -> None:
        """ONNX Runtime 은 처음 보는 배치 크기에서 수백 ms 가 걸린다 (실측 최대 271ms). 미리 한 번씩 돌린다."""
        img = np.zeros((720, 1280, 3), np.uint8)
        for n in range(1, max_batch + 1):
            boxes = np.array([[10 + 60 * i, 100, 60 + 60 * i, 300] for i in range(n)], np.float32)
            self.extract(img, boxes)

    def extract(self, image, boxes):
        b = clip_boxes(boxes, image.shape)
        if len(b) == 0:
            return np.zeros((0, max(self.dim, 1)), np.float32)
        xywh = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                         b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1).astype(np.float32)
        feats = self._reid(image, xywh)
        dim = next((len(f) for f in feats if f is not None), self.dim or 1)
        self.dim = dim
        arr = np.stack([np.asarray(f, np.float32).ravel() if f is not None else np.zeros(dim, np.float32)
                        for f in feats])
        return _l2(arr)


def build_extractors(icfg) -> list[FeatureExtractor]:
    exts: list[FeatureExtractor] = []
    for name, fc in icfg.features.items():
        if not fc.get("enabled", True):
            continue
        if name == "reid":
            ext = ReidExtractor(fc.model, fc.get("device", "cuda"), fc.get("fp16", True))
            if fc.get("warmup", True):
                ext.warmup()
            exts.append(ext)
        elif name == "hsv":
            exts.append(HsvExtractor(fc.get("h_bins", 16), fc.get("s_bins", 8), fc.get("v_min", 30)))
        else:
            raise ValueError(f"알 수 없는 특징: {name}")
    return exts


def extract_all(exts: list[FeatureExtractor], image: np.ndarray, boxes: np.ndarray) -> dict[str, np.ndarray]:
    return {e.name: e.extract(image, boxes) for e in exts}


def sample_quality(box: np.ndarray, image_shape, others: np.ndarray, score: float,
                   min_h: float = 60.0) -> float:
    """갤러리에 넣을 만한 샘플인지 0..1. 작거나, 프레임에 잘리거나, 다른 사람과 겹치면 낮다."""
    h, w = image_shape[:2]
    x1, y1, x2, y2 = box[:4]
    bh, bw = y2 - y1, x2 - x1
    if bh <= 0 or bw <= 0:
        return 0.0
    size = min(1.0, bh / (2 * min_h))
    edge = 0.5 if (x1 <= 2 or y1 <= 2 or x2 >= w - 3 or y2 >= h - 3) else 1.0
    aspect = 1.0 if 1.2 <= bh / bw <= 5.0 else 0.6
    ov = max_iou(box[None, :4], others)[0] if len(others) else 0.0
    return float(size * edge * aspect * (1.0 - ov) * min(1.0, score / 0.6))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)


def max_iou(a: np.ndarray, b: Optional[np.ndarray]) -> np.ndarray:
    if b is None or len(b) == 0:
        return np.zeros(len(np.asarray(a).reshape(-1, 4)), np.float32)
    return iou_matrix(a, b).max(axis=1)
