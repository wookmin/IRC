"""대상 식별기: 추적기 track_id 와 '실제 대상'을 분리해 관리한다.

판정 기준을 두 가지로 나눈다.
  정상 추적 : 확정된 track_id 가 그대로 있고 다른 사람과 겹치지 않으면 그 트랙을 믿는다.
              외형은 verify_every_n 프레임마다 확인해, 연속으로 어긋나면(ID 뒤바뀜 의심) 신뢰를 철회한다.
  재확정    : 대상 트랙이 없거나, 겹침 뒤 분리됐거나, 장면이 바뀌었을 때.
              칼만 예측 위치 근처(시간에 따라 넓어지는 게이트) 후보만 비교하고,
              대상 절대 유사도, 점수(대상 - 오답 최대), 1·2등 점수 차를 모두 넘은 후보가
              최근 K 프레임 투표에서 충분히 1등이어야 확정한다. 불확실하면 확정하지 않는다.

갤러리 갱신은 확정 상태에서 대상이 고립돼 있고 품질·점수가 충분할 때만 한다.
대상과 너무 닮은 사람(거울상, 같은 의상)은 오답 갤러리에 넣지 않는다.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..types import IdentityStatus, Track
from .features import FeatureExtractor, extract_all, iou_matrix, sample_quality
from .gallery import CandidateScore, Gallery, NegativeBank, Sample, Scorer
from .motion import PointKalman

log = logging.getLogger(__name__)


@dataclass
class IdentityResult:
    frame_id: int
    t: float
    status: IdentityStatus
    track_id: Optional[int] = None
    box: Optional[np.ndarray] = None
    point: Optional[np.ndarray] = None          # 측정된 목표점(상체 중심), 웹캠 좌표
    predicted: Optional[np.ndarray] = None      # 칼만 예측 위치
    confidence: float = 0.0
    reason: str = ""
    candidates: list[CandidateScore] = field(default_factory=list)
    gate_center: Optional[np.ndarray] = None
    gate_radius: Optional[float] = None         # None = 화면 전체
    votes: list = field(default_factory=list)
    gallery_size: int = 0
    negative_people: int = 0
    events: list[str] = field(default_factory=list)
    feature_ms: float = 0.0


class TargetIdentifier:
    def __init__(self, icfg, extractors: list[FeatureExtractor], scorer: Optional[Scorer] = None):
        self.cfg = icfg
        self.exts = extractors
        weights = {e.name: float(icfg.features[e.name].get("weight", 1.0)) for e in extractors}
        g = icfg.gallery
        self.scorer = scorer or Scorer(weights, g.aggregate, g.topk)
        self.kf = PointKalman(icfg.kalman.accel_noise, icfg.kalman.meas_noise_px)
        self.target: Optional[Gallery] = None
        self.neg = NegativeBank(g.negative_max_people, g.negative_max_per_person)
        self._reset_tracking_state()
        self.pending_sel: Optional[tuple[int, float]] = None
        self.lookalikes: set[int] = set()
        self._feature_ms = 0.0

    # ------------------------------------------------------------------ 상태
    def _reset_tracking_state(self) -> None:
        self.tid: Optional[int] = None
        self.needs_verify = False
        self.fail_count = 0
        self.votes: deque = deque(maxlen=int(self.cfg.reacquire.vote_window))
        self.last_confirmed_t = -1e9
        self.last_h = 100.0
        self.verify_counter = 0
        self.last_neg_update = -1e9
        self.init_until = -1e9
        self.status = IdentityStatus.NONE
        self.confidence = 0.0
        self.force_full = False
        self.kf.reset()

    @property
    def has_target(self) -> bool:
        return self.target is not None

    def clear(self) -> None:
        self.target = None
        self.neg.clear()
        self.pending_sel = None
        self.lookalikes.clear()
        self._reset_tracking_state()

    def request_select(self, track_id: int, t: float) -> None:
        """대상 선택 요청. 실제 등록은 다음 update() 에서 겹침 여부를 보고 한다."""
        self.clear()
        self.pending_sel = (int(track_id), t + float(self.cfg.select.pending_timeout_s))

    # ------------------------------------------------------------------ 유틸
    def _point(self, box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = box[:4]
        return np.array([(x1 + x2) / 2, y1 + (y2 - y1) * self.cfg.upper_body_ratio], float)

    def _feats(self, image, boxes) -> dict[str, np.ndarray]:
        import time
        t0 = time.perf_counter()
        f = extract_all(self.exts, image, boxes)
        self._feature_ms += (time.perf_counter() - t0) * 1000
        return f

    @staticmethod
    def _take(f: dict[str, np.ndarray], idx) -> dict[str, np.ndarray]:
        return {k: v[idx] for k, v in f.items()}

    def _isolated(self, i: int, boxes: np.ndarray) -> bool:
        x1, y1, x2, y2 = boxes[i, :4]
        pad = (y2 - y1) * self.cfg.gallery_update.isolation_h
        e = np.array([x1 - pad, y1 - pad, x2 + pad, y2 + pad])
        others = np.delete(boxes, i, 0)
        if len(others) == 0:
            return True
        return not (iou_matrix(e[None], others) > 0).any()

    def _overlap(self, i: int, boxes: np.ndarray) -> float:
        others = np.delete(boxes, i, 0)
        return float(iou_matrix(boxes[i:i + 1], others).max()) if len(others) else 0.0

    def _scores(self, q: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        s_t = self.scorer.score(q, self.target)
        s_n = self.neg.max_score(q, self.scorer)
        return s_t, s_n

    # ------------------------------------------------------------------ 등록
    def _register(self, i: int, tracks: list[Track], boxes: np.ndarray, image, t: float,
                  frame_id: int, events: list) -> None:
        f = self._feats(image, boxes)
        g = self.cfg.gallery
        self.target = Gallery(int(g.target_max))
        tq = sample_quality(boxes[i], image.shape, np.delete(boxes, i, 0), tracks[i].score)
        self.target.add(Sample(self._take(f, i), t, tq, pinned=True, frame_id=frame_id))
        tf = self._take(f, i)
        ious = iou_matrix(boxes[i:i + 1], boxes)[0]
        n_neg = 0
        for j, tr in enumerate(tracks):
            if j == i:
                continue
            if ious[j] >= self.cfg.select.overlap_iou:
                continue                      # 대상 픽셀이 섞인 크롭은 오답으로 쓰지 않음
            fj = self._take(f, j)
            if self.scorer.pair(tf, fj) >= g.lookalike_sim:
                self.lookalikes.add(tr.track_id)
                events.append(f"lookalike:{tr.track_id}")
                continue
            q = sample_quality(boxes[j], image.shape, np.delete(boxes, j, 0), tr.score)
            self.neg.add(f"t{tr.track_id}", Sample(fj, t, q, pinned=True, frame_id=frame_id), pinned=True)
            n_neg += 1
        self.tid = tracks[i].track_id
        self.status = IdentityStatus.CONFIRMED
        self.kf.update(self._point(boxes[i]), t)
        self.last_confirmed_t = t
        self.last_h = float(boxes[i, 3] - boxes[i, 1])
        self.init_until = t + float(self.cfg.select.initial_window_s)
        self.last_neg_update = t
        events.append(f"registered:{self.tid} neg={n_neg}")

    # ------------------------------------------------------------------ 메인
    def apply_camera_motion(self, warp: np.ndarray) -> None:
        """카메라 자체 움직임(이전 → 이번 프레임 2x3 변환)만큼 위치 예측도 옮긴다 (8단계).
        이렇게 하면 칼만 속도에는 사람 자신의 움직임만 남고, 팔이 빠르게 돌 때 재확정 게이트가 엉뚱한 곳을 보지 않는다."""
        if self.kf.valid:
            W = np.asarray(warp, float).reshape(2, 3)
            self.kf.x[:2] = W[:, :2] @ self.kf.x[:2] + W[:, 2]
            self.kf.x[2:] = W[:, :2] @ self.kf.x[2:]

    def update(self, tracks: list[Track], image: np.ndarray, t: float, frame_id: int,
               scene_cut: bool = False) -> IdentityResult:
        self._feature_ms = 0.0
        events: list[str] = []
        boxes = (np.stack([tr.box_cam[:4] for tr in tracks]).astype(np.float32)
                 if tracks else np.zeros((0, 4), np.float32))
        index = {tr.track_id: i for i, tr in enumerate(tracks)}
        self.kf.predict(t)

        if scene_cut:
            events.append("scene_cut")
            self.pending_sel = None if self.target is None else self.pending_sel
            # 위치 예측과 트랙 신뢰만 버리고 외형 갤러리는 유지한다. 위치를 모르므로 화면 전체에서 찾는다
            self.kf.reset()
            self.tid = None
            self.needs_verify = False
            self.votes.clear()
            self.force_full = True

        # 선택 대기 ---------------------------------------------------------
        if self.pending_sel is not None:
            ptid, deadline = self.pending_sel
            i = index.get(ptid)
            if i is None:
                self.pending_sel = None
                events.append("select_cancel:track_gone")
                return self._result(frame_id, t, IdentityStatus.NONE, reason="선택한 트랙이 사라짐",
                                    events=events)
            if self._overlap(i, boxes) >= self.cfg.select.overlap_iou:
                if t > deadline:
                    self.pending_sel = None
                    events.append("select_cancel:overlap_timeout")
                    return self._result(frame_id, t, IdentityStatus.NONE,
                                        reason="겹침이 풀리지 않아 선택 취소", events=events)
                return self._result(frame_id, t, IdentityStatus.PENDING, track_id=ptid, box=boxes[i],
                                    reason="겹쳐 있어 등록 보류 (분리되면 자동 등록)", events=events)
            self.pending_sel = None
            self._register(i, tracks, boxes, image, t, frame_id, events)
            return self._result(frame_id, t, IdentityStatus.CONFIRMED, track_id=self.tid, box=boxes[i],
                                point=self._point(boxes[i]), confidence=1.0, reason="등록", events=events)

        if self.target is None:
            return self._result(frame_id, t, IdentityStatus.NONE, reason="대상 미선택", events=events)

        # 정상 추적 ---------------------------------------------------------
        cur = index.get(self.tid) if self.tid is not None else None
        if cur is not None:
            box = boxes[cur]
            if self._overlap(cur, boxes) >= self.cfg.overlap.iou:
                self.needs_verify = True
                self.votes.clear()
                self.kf.update(self._point(box), t)
                self.last_h = float(box[3] - box[1])
                return self._result(frame_id, t, IdentityStatus.OCCLUDED, track_id=self.tid, box=box,
                                    point=self._point(box), confidence=0.3,
                                    reason="다른 사람과 겹침: 트랙만 따라감", events=events)
            if not self.needs_verify:
                res = self._normal(cur, tracks, boxes, image, t, frame_id, events)
                if res is not None:
                    return res
                # None 이면 ID 뒤바뀜 의심 → 재확정으로

        return self._reacquire(tracks, boxes, image, t, frame_id, events)

    def _normal(self, cur, tracks, boxes, image, t, frame_id, events) -> Optional[IdentityResult]:
        c = self.cfg
        box = boxes[cur]
        self.verify_counter += 1
        need_neg = (t - self.last_neg_update) >= c.gallery_update.negative_interval_s
        in_init = t <= self.init_until
        verify = (self.verify_counter % int(c.track.verify_every_n) == 0) or in_init
        cands: list[CandidateScore] = []
        if verify:
            idx = [cur]
            if need_neg:
                idx += [j for j in range(len(tracks)) if j != cur and self._isolated(j, boxes)]
            f = self._feats(image, boxes[idx])
            s_t, s_n = self._scores(f)
            score = float(s_t[0] - s_n[0])
            cands.append(CandidateScore(tracks[cur].track_id, float(s_t[0]), float(s_n[0]), box))
            ok = s_t[0] >= c.track.keep_abs_min and score >= c.track.keep_score_min
            self.fail_count = 0 if ok else self.fail_count + 1
            self.confidence = float(np.clip(score / 0.3, 0, 1))
            if self.fail_count >= int(c.track.swap_frames):
                events.append(f"swap_suspected:{self.tid}")
                self.tid = None
                self.fail_count = 0
                self.votes.clear()
                return None
            if ok:
                self._maybe_update_target(cur, tracks, boxes, image, t, frame_id, f, 0,
                                          float(s_t[0]), score, in_init, events)
            if need_neg and len(idx) > 1:
                self._maybe_update_negatives(idx[1:], tracks, boxes, image, t, frame_id,
                                             self._take(f, slice(1, None)), s_t[1:], s_n[1:], events)
                self.last_neg_update = t
        self.kf.update(self._point(box), t)
        self.last_confirmed_t = t
        self.last_h = float(box[3] - box[1])
        self.status = IdentityStatus.CONFIRMED
        return self._result(frame_id, t, IdentityStatus.CONFIRMED, track_id=self.tid, box=box,
                            point=self._point(box), confidence=self.confidence, reason="정상 추적",
                            candidates=cands, events=events)

    def _maybe_update_target(self, i, tracks, boxes, image, t, frame_id, f, fi, s_t, score,
                             in_init, events) -> None:
        c = self.cfg
        if not self._isolated(i, boxes):
            return
        q = sample_quality(boxes[i], image.shape, np.delete(boxes, i, 0), tracks[i].score)
        if q < c.gallery.min_quality:
            return
        pinned = in_init and sum(s.pinned for s in self.target.samples) < int(c.select.initial_samples)
        if not pinned:
            if t - self.target.last_update < c.gallery_update.interval_s or score < c.gallery_update.target_score_min:
                return
        sf = self._take(f, fi)
        sims = self.scorer.sample_sims({k: v[None] for k, v in sf.items()}, self.target)
        if sims.size and sims.max() >= c.gallery.dedup_sim:
            return
        self.target.add(Sample(sf, t, q, pinned=pinned, frame_id=frame_id))
        events.append("gallery+" + ("pinned" if pinned else ""))

    def _maybe_update_negatives(self, idx, tracks, boxes, image, t, frame_id, f, s_t, s_n, events) -> None:
        c = self.cfg
        for k, j in enumerate(idx):
            tr = tracks[j]
            q = sample_quality(boxes[j], image.shape, np.delete(boxes, j, 0), tr.score)
            if q < c.gallery.min_quality:
                continue
            if s_t[k] >= c.gallery.lookalike_sim:
                self.lookalikes.add(tr.track_id)
                continue
            if s_t[k] - s_n[k] > c.gallery_update.negative_score_max:
                continue
            self.neg.add(f"t{tr.track_id}", Sample(self._take(f, k), t, q, frame_id=frame_id))
            events.append(f"neg+:{tr.track_id}")

    def _reacquire(self, tracks, boxes, image, t, frame_id, events) -> IdentityResult:
        c = self.cfg.reacquire
        since = t - self.last_confirmed_t
        full = (not self.kf.valid) or since >= c.full_search_after_s or self.force_full
        center = self.kf.position(t) if self.kf.valid else None
        radius = None if full else (c.gate_radius_h + c.gate_growth_h_per_s * max(since, 0)) * self.last_h
        n = len(tracks)
        in_gate = np.ones(n, bool)
        if radius is not None and n:
            pts = np.stack([self._point(b) for b in boxes])
            in_gate = np.linalg.norm(pts - center, axis=1) <= radius
        if self.needs_verify and self.tid is not None and self.tid in {tr.track_id for tr in tracks}:
            in_gate[[i for i, tr in enumerate(tracks) if tr.track_id == self.tid][0]] = True
        idx = np.flatnonzero(in_gate)
        cands: list[CandidateScore] = []
        if len(idx):
            f = self._feats(image, boxes[idx])
            s_t, s_n = self._scores(f)
            for k, i in enumerate(idx):
                cands.append(CandidateScore(tracks[i].track_id, float(s_t[k]), float(s_n[k]), boxes[i],
                                            overlapped=self._overlap(i, boxes) >= self.cfg.overlap.iou))
        valid = [cd for cd in cands if not cd.overlapped]
        best = max(valid, key=lambda cd: cd.score) if valid else None
        reason = "후보 없음"
        ok = False
        if best is not None:
            second = max((cd.score for cd in cands if cd is not best), default=-np.inf)
            if best.s_target < c.abs_min:
                reason = f"대상 유사도 부족 {best.s_target:.2f}<{c.abs_min}"
            elif best.score < c.score_min:
                reason = f"점수 부족 {best.score:.2f}<{c.score_min}"
            elif best.score - second < c.margin_min:
                reason = f"1·2등 차이 부족 {best.score - second:.2f}<{c.margin_min}"
            else:
                ok = True
        self.votes.append(best.track_id if ok else None)
        nv = sum(1 for v in self.votes if best is not None and v == best.track_id)
        if ok and nv >= int(c.vote_min):
            prev = self.tid
            self.tid = best.track_id
            self.needs_verify = False
            self.force_full = False
            self.fail_count = 0
            self.votes.clear()
            self.kf.update(self._point(best.box), t)
            self.last_confirmed_t = t
            self.last_h = float(best.box[3] - best.box[1])
            self.confidence = float(np.clip(best.score / 0.3, 0, 1))
            self.status = IdentityStatus.CONFIRMED
            events.append(f"confirmed:{self.tid}" + (f" (from {prev})" if prev not in (None, self.tid) else ""))
            return self._result(frame_id, t, IdentityStatus.CONFIRMED, track_id=self.tid, box=best.box,
                                point=self._point(best.box), confidence=self.confidence, reason="재확정",
                                candidates=cands, gate_center=center, gate_radius=radius, events=events)
        if ok:
            reason = f"투표 중 {nv}/{c.vote_min}"
        lost = (t - self.last_confirmed_t) >= self.cfg.lost_after_s
        self.status = IdentityStatus.LOST if lost else IdentityStatus.PENDING
        return self._result(frame_id, t, self.status, reason=reason, candidates=cands,
                            gate_center=center, gate_radius=radius, events=events)

    def _result(self, frame_id, t, status, **kw) -> IdentityResult:
        r = IdentityResult(frame_id=frame_id, t=t, status=status, **kw)
        r.predicted = self.kf.position(t) if self.kf.valid else None
        r.votes = list(self.votes)
        r.gallery_size = len(self.target) if self.target is not None else 0
        r.negative_people = len(self.neg)
        r.feature_ms = self._feature_ms
        if r.gate_center is None and status in (IdentityStatus.PENDING, IdentityStatus.LOST):
            r.gate_center = r.predicted
        return r
