"""2단계 테스트. YOLO 테스트는 GPU·가중치가 없으면 건너뛴다."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from robocam.capture import SyntheticSource
from robocam.config import ROOT, load_config
from robocam.vision.gmc import MaskedSparseFlowGMC
from robocam.vision.pipeline import GroundTruthDetector, VisionPipeline
from robocam.vision.scene_cut import SceneCutDetector
from robocam.vision.tracker import PersonTracker
from robocam.vision.tv import TvRegion, TvState, inside_ratio

CFG = load_config()


def _tv_cfg(**kw):
    c = load_config().vision.tv
    c.update(kw)
    return c


# ---------------------------------------------------------------- TV 영역
def test_tv_filter_modes_without_tv():
    boxes = np.array([[0, 0, 10, 10, 0.9, 0]], np.float32)
    for mode, want in (("auto", True), ("on", False), ("off", True)):
        tv = TvRegion(_tv_cfg(filter=mode))
        tv.update(np.zeros((0, 6), np.float32), 0.0)
        assert tv.filter_mask(boxes)[0] == want, mode


def test_tv_filter_inside_outside_and_hold():
    tv = TvRegion(_tv_cfg(filter="auto", hold_s=1.0, margin_px=0))
    tv.update(np.array([[100, 100, 500, 400, 0.9, 62]], np.float32), t=0.0)
    persons = np.array([[200, 150, 260, 350, 0.9, 0],     # 안
                        [10, 150, 70, 350, 0.9, 0],       # 밖
                        [470, 150, 530, 350, 0.9, 0]],    # 절반 걸침 (50% < 60%)
                       np.float32)
    assert tv.filter_mask(persons).tolist() == [True, False, False]
    assert tv.update(np.zeros((0, 6), np.float32), t=0.5).source == "held"
    assert tv.update(np.zeros((0, 6), np.float32), t=2.0).source == "none"


def test_inside_ratio_quad():
    quad = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    st = TvState(np.array([0, 0, 100, 100], np.float32), quad, "quad")
    r = inside_ratio(np.array([[50, 0, 150, 100]], np.float32), st)
    assert r[0] == pytest.approx(0.5, abs=1e-3)


# ---------------------------------------------------------------- 장면 전환
def _texture(seed, shape=(360, 640)):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (shape[0] // 20, shape[1] // 20, 3), dtype=np.uint8)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def test_scene_cut_detects_change_not_small_shift():
    det = SceneCutDetector(CFG.vision.scene_cut)
    a = _texture(0)
    assert not det.update(a, None, 0.0).is_cut
    shifted = np.roll(a, 6, axis=1)                    # 카메라가 조금 움직인 것
    assert not det.update(shifted, None, 0.1).is_cut
    b = cv2.cvtColor(_texture(1), cv2.COLOR_BGR2HSV)    # 색 분포가 전혀 다른 장면
    b[..., 0] = (b[..., 0] // 3 + 120) % 180
    b = cv2.cvtColor(b, cv2.COLOR_HSV2BGR)
    r = det.update(b, None, 1.0)
    assert r.is_cut, r


# ---------------------------------------------------------------- GMC
def _shift(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)


def test_masked_gmc_recovers_translation():
    g = MaskedSparseFlowGMC(downscale=2)
    a = _texture(3, (480, 640))
    g.apply(a)
    H = g.apply(_shift(a, 8, -4))
    assert g.last.ok
    assert H[0, 2] == pytest.approx(8, abs=1.0) and H[1, 2] == pytest.approx(-4, abs=1.0)


def test_masked_gmc_ignores_excluded_region():
    """오른쪽 절반은 다르게 움직이지만 마스크로 왼쪽만 보면 왼쪽 움직임이 나와야 한다."""
    g = MaskedSparseFlowGMC(downscale=2)
    a = _texture(4, (480, 640))
    region = np.zeros((480, 640), np.uint8)
    region[:, :300] = 255
    g.set_region(region)
    g.apply(a)
    b = a.copy()
    b[:, :320] = _shift(a, 6, 0)[:, :320]
    b[:, 320:] = _shift(a, -10, 5)[:, 320:]
    H = g.apply(b)
    assert H[0, 2] == pytest.approx(6, abs=1.0) and abs(H[1, 2]) < 1.0


# ---------------------------------------------------------------- 추적기
def test_tracker_stable_ids_on_synthetic_and_reset_no_reuse():
    gt = GroundTruthDetector()
    pipe = VisionPipeline(CFG.vision, gt)
    src = SyntheticSource(1280, 720, 30, 5, seed=0, mode="step", n_frames=120).start()
    ids = set()
    while (f := src.read()) is not None:
        gt.meta = f.meta
        ids |= {t.track_id for t in pipe.process(f).tracks}
    assert ids == {1, 2, 3, 4, 5}
    pipe.reset()
    src2 = SyntheticSource(1280, 720, 30, 5, seed=0, mode="step", n_frames=5).start()
    new = set()
    while (f := src2.read()) is not None:
        gt.meta = f.meta
        new |= {t.track_id for t in pipe.process(f).tracks}
    assert new and min(new) > 5                    # 초기화 후 번호 재사용 없음


def test_tracker_excludes_people_outside_tv():
    tc = CFG.vision.tracker
    tv = TvRegion(_tv_cfg(filter="auto"))
    tv.update(np.array([[100, 100, 900, 600, 0.9, 62]], np.float32), 0.0)
    persons = np.array([[200, 200, 260, 450, 0.9, 0], [950, 200, 1010, 450, 0.9, 0]], np.float32)
    keep = tv.filter_mask(persons)
    tr = PersonTracker(tc, "none")
    img = np.zeros((720, 1280, 3), np.uint8)
    for i in range(3):
        tracks = tr.update(persons[keep], img, None, i, 0.0)
    assert len(tracks) == 1


# ---------------------------------------------------------------- YOLO (선택)
def _yolo_ready():
    try:
        import torch
        return torch.cuda.is_available() and (ROOT / CFG.vision.model).exists()
    except ImportError:
        return False


@pytest.mark.skipif(not _yolo_ready(), reason="CUDA 또는 모델 가중치 없음")
def test_yolo_detects_people_on_sample_image():
    from ultralytics.utils import ASSETS
    from robocam.vision.detector import YoloDetector
    det = YoloDetector(CFG.vision)
    img = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    d = det.detect(img)
    assert len(d.persons) >= 3
    assert d.persons.shape[1] == 6


# ---------------------------------------------------------------- 회귀: 화면 속 작은 모니터 오검출 (실영상 784프레임)
def test_small_tv_detection_is_ignored():
    tv = TvRegion(_tv_cfg(filter="auto", min_area_ratio=0.10))
    st = tv.update(np.array([[1338, 558, 1396, 612, 0.55, 62]], np.float32), 0.0, (1080, 1920, 3))
    assert st.source == "none"
    persons = np.array([[200, 400, 260, 650, 0.9, 0]], np.float32)
    assert tv.filter_mask(persons).tolist() == [True]       # 멤버가 제외되면 안 됨


def test_full_frame_tv_mode():
    tv = TvRegion(_tv_cfg(filter="auto"), full_frame=True)
    st = tv.update(np.zeros((0, 6), np.float32), 0.0, (720, 1280, 3))
    assert st.source == "full_frame" and st.box_cam.tolist() == [0, 0, 1280, 720]


def test_scene_cut_not_triggered_by_roi_change():
    det = SceneCutDetector(CFG.vision.scene_cut)
    a = _texture(5, (720, 1280))
    det.update(a, None, 0.0)
    r = det.update(a, np.array([1000, 300, 1100, 400], np.float32), 0.1)   # 비교 영역만 바뀜
    assert not r.is_cut and det.roi_changes == 1
