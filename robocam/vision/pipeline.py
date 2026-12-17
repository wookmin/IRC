"""비전 파이프라인: 검출 → TV 영역 → TV 밖 제외 → 장면 전환 → 추적.

검출기는 교체 가능하다 (detect(image) -> Detections 만 맞추면 됨). 테스트에서는 정답 박스를 내는
가짜 검출기를 넣는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..latency import LatencyRecorder
from ..types import Frame, Track, now
from .detector import Detections
from .gmc import GmcInfo, MaskedSparseFlowGMC
from .scene_cut import CutResult, SceneCutDetector
from .tracker import PersonTracker
from .tv import TvRegion, TvState, tv_mask_image


@dataclass
class VisionResult:
    frame_id: int
    t_capture: float
    t_done: float
    tracks: list[Track]
    outside: np.ndarray                 # TV 밖이라 제외된 사람 검출 (N,6)
    tv: TvState
    cut: CutResult
    gmc: Optional[GmcInfo] = None       # 추적기가 쓴 전역 움직임 (TV 또는 전체)
    camera_motion: Optional[GmcInfo] = None   # TV 바깥(방 배경)으로 추정한 실제 카메라 움직임
    extra_tracks: dict = field(default_factory=dict)   # GMC 비교용 추가 추적기 결과


class VisionPipeline:
    def __init__(self, vcfg, detector, latency: Optional[LatencyRecorder] = None,
                 compare_trackers: Optional[list[PersonTracker]] = None,
                 measure_camera_motion: bool = True, full_frame_tv: bool = False):
        self.cfg = vcfg
        self.detector = detector
        self.lat = latency or LatencyRecorder()
        self.tv = TvRegion(vcfg.tv, full_frame=full_frame_tv)
        self.cut = SceneCutDetector(vcfg.scene_cut)
        self.cut_enabled = bool(vcfg.scene_cut.get("enabled", True))
        self.tracker = PersonTracker(vcfg.tracker)
        self.compare = compare_trackers or []
        # 프레임 전체가 TV 면 TV 바깥(방 배경)이 없으므로 카메라 움직임은 잴 수 없다
        self.cam_gmc = MaskedSparseFlowGMC() if (measure_camera_motion and not full_frame_tv) else None

    def reset(self) -> None:
        self.tracker.reset()
        for t in self.compare:
            t.reset()

    def process(self, frame: Frame, ego_warp: Optional[np.ndarray] = None) -> VisionResult:
        img = frame.image
        t0 = now()
        with self.lat.stage("vision.detect"):
            dets: Detections = self.detector.detect(img)
        tv = self.tv.update(dets.tvs, frame.t_capture, img.shape)
        keep = self.tv.filter_mask(dets.persons)
        persons, outside = dets.persons[keep], dets.persons[~keep]
        kpts = dets.person_kpts[keep] if dets.person_kpts is not None else None
        mask = tv_mask_image(img.shape, tv)

        if self.cut_enabled:
            with self.lat.stage("vision.scene_cut"):
                cut = self.cut.update(img, tv.box_cam, frame.t_capture)
        else:
            cut = CutResult(False, 0.0, 0.0)
        if cut.is_cut and self.cfg.scene_cut.reset_tracker:
            self.reset()

        cam_motion = None
        if self.cam_gmc is not None:
            with self.lat.stage("vision.camera_motion"):
                if mask is not None:
                    self.cam_gmc.set_region(mask, invert=True)
                    self.cam_gmc.apply(img, dets.persons[:, :4])
                    cam_motion = self.cam_gmc.last
                else:
                    self.cam_gmc.reset_params()

        with self.lat.stage("vision.track"):
            tracks = self.tracker.update(persons, img, mask, frame.frame_id, frame.t_capture, kpts, ego_warp)
        extra = {}
        for tr in self.compare:
            with self.lat.stage(f"vision.track[{tr.label}]"):
                extra[tr.label] = tr.update(persons, img, mask, frame.frame_id, frame.t_capture)
        t1 = now()
        self.lat.record("vision.total", t1 - t0)
        self.lat.record("vision.capture_to_tracks", t1 - frame.t_capture)
        return VisionResult(frame.frame_id, frame.t_capture, t1, tracks, outside, tv, cut,
                            self.tracker.gmc.last if self.tracker.gmc else None, cam_motion, extra)


class GroundTruthDetector:
    """합성 소스의 정답 박스를 검출 결과처럼 내보낸다 (YOLO 없이 추적·필터 테스트용)."""

    def __init__(self, score: float = 0.9, tv_from_meta: bool = True):
        self.score = score
        self.tv_from_meta = tv_from_meta
        self.meta: dict = {}

    def detect(self, image: np.ndarray) -> Detections:
        people = self.meta.get("people", [])
        p = np.array([[*q["box_cam"], self.score, 0] for q in people], np.float32).reshape(-1, 6)
        tvs = np.zeros((0, 6), np.float32)
        if self.tv_from_meta and "tv_corners_cam" in self.meta:
            c = np.array(self.meta["tv_corners_cam"], np.float32)
            tvs = np.array([[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max(), 0.9, 62]],
                           np.float32)
        return Detections(p, tvs)


def full_frame_tv(cfg) -> bool:
    """vision.tv.full_frame 설정 해석. auto 면 영상 파일 입력일 때 프레임 전체를 TV 로 본다."""
    v = cfg.vision.tv.get("full_frame", "auto")
    if v == "auto":
        return cfg.source.kind == "video"
    return bool(v)
