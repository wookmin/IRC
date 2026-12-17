"""외형 갤러리와 점수 계산.

Gallery      : 한 사람의 샘플 묶음. 최초 샘플(pinned)은 지우지 않는다.
Scorer       : 특징별 유사도를 가중합(fused)하고 샘플들에 대해 max 또는 top-k 평균으로 모은다.
NegativeBank : 대상이 아닌 사람들의 갤러리 묶음(사람별). 점수 = 대상 유사도 - 오답 최대 유사도.

샘플 삭제 정책
  - 대상: 가득 차면 pinned 가 아닌 것 중 가장 오래된 것부터 지운다 (조명·각도 변화를 따라가도록 최신 유지)
  - 오답: 사람 수가 넘치면 가장 오래 갱신되지 않은 사람(LRU)부터, 사람별 샘플도 오래된 것부터
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Sample:
    feats: dict[str, np.ndarray]      # 특징 이름 → (D,)
    t: float
    quality: float
    pinned: bool = False
    frame_id: int = -1


class Gallery:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self.samples: list[Sample] = []
        self._cache: Optional[dict[str, np.ndarray]] = None
        self.last_update = -1e9

    def __len__(self) -> int:
        return len(self.samples)

    def matrix(self, name: str) -> np.ndarray:
        if self._cache is None:
            self._cache = {k: np.stack([s.feats[k] for s in self.samples]) for k in self.samples[0].feats} \
                if self.samples else {}
        return self._cache.get(name, np.zeros((0, 1), np.float32))

    def add(self, s: Sample) -> None:
        self.samples.append(s)
        self.last_update = s.t
        while len(self.samples) > self.max_size:
            idx = next((i for i, x in enumerate(self.samples) if not x.pinned), None)
            if idx is None:
                break
            self.samples.pop(idx)
        self._cache = None


class Scorer:
    def __init__(self, weights: dict[str, float], aggregate: str = "topk", topk: int = 3):
        tot = sum(weights.values())
        self.weights = {k: v / tot for k, v in weights.items()}
        self.aggregate = aggregate
        self.topk = topk

    def sample_sims(self, q: dict[str, np.ndarray], g: Gallery) -> np.ndarray:
        """(N 질의, M 샘플) fused 유사도."""
        n = len(next(iter(q.values())))
        if len(g) == 0:
            return np.zeros((n, 0), np.float32)
        out = np.zeros((n, len(g)), np.float32)
        for k, w in self.weights.items():
            out += w * (q[k] @ g.matrix(k).T)
        return out

    def score(self, q: dict[str, np.ndarray], g: Gallery) -> np.ndarray:
        """(N,) 갤러리에 대한 유사도. 갤러리가 비면 -inf."""
        s = self.sample_sims(q, g)
        if s.shape[1] == 0:
            return np.full(s.shape[0], -np.inf, np.float32)
        if self.aggregate == "max" or s.shape[1] <= 1:
            return s.max(axis=1)
        k = min(self.topk, s.shape[1])
        return np.sort(s, axis=1)[:, -k:].mean(axis=1)

    def pair(self, a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
        return float(sum(w * float(a[k] @ b[k]) for k, w in self.weights.items()))


@dataclass
class NegativePerson:
    key: str
    gallery: Gallery
    last_seen: float = 0.0
    pinned: bool = False


class NegativeBank:
    def __init__(self, max_people: int, max_per_person: int):
        self.max_people = max_people
        self.max_per_person = max_per_person
        self.people: dict[str, NegativePerson] = {}

    def __len__(self) -> int:
        return len(self.people)

    def add(self, key: str, s: Sample, pinned: bool = False) -> None:
        p = self.people.get(key)
        if p is None:
            p = NegativePerson(key, Gallery(self.max_per_person), s.t, pinned)
            self.people[key] = p
            self._evict()
        p.gallery.add(s)
        p.last_seen = s.t

    def _evict(self) -> None:
        while len(self.people) > self.max_people:
            cands = [p for p in self.people.values() if not p.pinned] or list(self.people.values())
            old = min(cands, key=lambda p: p.last_seen)
            del self.people[old.key]

    def max_score(self, q: dict[str, np.ndarray], scorer: Scorer) -> np.ndarray:
        """(N,) 오답들 중 가장 닮은 사람의 유사도. 오답이 없으면 0."""
        n = len(next(iter(q.values())))
        if not self.people:
            return np.zeros(n, np.float32)
        return np.max(np.stack([scorer.score(q, p.gallery) for p in self.people.values()]), axis=0)

    def clear(self) -> None:
        self.people.clear()


@dataclass
class CandidateScore:
    track_id: int
    s_target: float
    s_negative: float
    box: np.ndarray = field(repr=False, default=None)
    overlapped: bool = False
    in_gate: bool = True

    @property
    def score(self) -> float:
        return self.s_target - self.s_negative
