"""5단계 테스트: 머리 추정, 키포인트가 추적기를 거쳐 올바른 트랙에 붙는지, 크롭 구도, 화각 모델, 글자."""
import math

import numpy as np
import pytest

from robocam.config import load_config
from robocam.vision.camera_model import PinholeModel
from robocam.vision.framing import CropFramer
from robocam.vision.head import estimate_head
from robocam.vision.overlay import put_text
from robocam.vision.tracker import PersonTracker


def person_kpts(cx, top, scale=1.0, face=True, ears=True, nose=True, shoulders=True):
    """정면 사람 (17, 3). 머리 중심 (cx, top + 40*scale)."""
    k = np.zeros((17, 3), np.float32)
    hy = top + 40 * scale
    if nose:
        k[0] = [cx, hy + 10 * scale, 0.9]
    if face:
        k[1] = [cx + 12 * scale, hy, 0.9]
        k[2] = [cx - 12 * scale, hy, 0.9]
    if ears:
        k[3] = [cx + 26 * scale, hy + 2 * scale, 0.8]
        k[4] = [cx - 26 * scale, hy + 2 * scale, 0.8]
    if shoulders:
        k[5] = [cx + 60 * scale, hy + 80 * scale, 0.9]
        k[6] = [cx - 60 * scale, hy + 80 * scale, 0.9]
    return k


BOX = np.array([400, 100, 560, 500], float)


def test_head_front_uses_face_points():
    h = estimate_head(person_kpts(480, 100), BOX)
    assert h.source == "face" and h.facing == "front"
    assert h.center[0] == pytest.approx(480, abs=1) and h.center[1] == pytest.approx(141, abs=3)
    assert h.width == pytest.approx(1.15 * 52, rel=0.05)


def test_head_back_view_uses_ears():
    h = estimate_head(person_kpts(480, 100, face=False, nose=False), BOX)
    assert h.source == "face" and h.facing == "back"
    assert h.center[0] == pytest.approx(480, abs=1)


def test_head_from_shoulders_when_no_head_points():
    h = estimate_head(person_kpts(480, 100, face=False, nose=False, ears=False), BOX)
    assert h.source == "shoulders" and h.facing == "back"
    assert h.center[1] < 220 - 0.5 * 120 + 1          # 어깨선(220)보다 위
    assert h.center[0] == pytest.approx(480, abs=1)


def test_head_box_fallback_and_no_kpts():
    for kp in (None, np.zeros((17, 3), np.float32)):
        h = estimate_head(kp, BOX)
        assert h.source == "box" and BOX[1] < h.center[1] < BOX[1] + 0.3 * (BOX[3] - BOX[1])


def test_head_side_profile_width_not_degenerate():
    k = person_kpts(480, 100, ears=False)
    k[1, :2] = k[2, :2] + [1, 0]                       # 옆얼굴: 두 눈이 거의 겹침
    h = estimate_head(k, BOX)
    assert h.width >= 0.12 * (BOX[2] - BOX[0])


def test_keypoints_follow_their_track_through_tracker():
    """검출 순서를 프레임마다 뒤섞어도 각 트랙의 키포인트는 자기 사람 것이어야 한다."""
    cfg = load_config(["config/face.yaml"])
    tr = PersonTracker(cfg.vision.tracker, gmc_method="none")
    img = np.zeros((720, 1280, 3), np.uint8)
    rng = np.random.default_rng(0)
    people = [(300, 100), (700, 150), (1000, 120)]
    owner = {}
    for f in range(40):
        order = rng.permutation(3)
        boxes, kps = [], []
        for i in order:
            cx, top = people[i]
            cx += 2 * f
            boxes.append([cx - 80, top, cx + 80, top + 400, 0.9, 0])
            k = person_kpts(cx, top)
            k[:, 2] = np.where(k[:, 2] > 0, 0.5 + 0.1 * i, 0)      # 사람마다 다른 신뢰도로 표시
            kps.append(k)
        tracks = tr.update(np.array(boxes, np.float32), img, None, f, f / 30, np.stack(kps))
        for t in tracks:
            assert t.kpts is not None
            who = int(round((t.kpts[0, 2] - 0.5) / 0.1))
            cx_box = (t.box_cam[0] + t.box_cam[2]) / 2
            assert abs(t.kpts[0, 0] - cx_box) < 20                 # 키포인트가 자기 박스 안
            owner.setdefault(t.track_id, who)
            assert owner[t.track_id] == who
    assert len(owner) == 3


def test_pinhole_angles():
    cam = PinholeModel(1920, 1080, 70.0)
    assert cam.angles(960, 540) == (0.0, 0.0)
    ax, ay = cam.angles(1920, 540)
    assert math.degrees(ax) == pytest.approx(35.0)
    _, ay = cam.angles(960, 0)
    assert ay > 0                                                   # 위쪽 +
    assert not cam.measured
    assert PinholeModel.from_cfg(load_config().camera, 1920, 1080).measured is False


def test_crop_framer_centers_head_stays_inside_and_releases():
    fr = load_config().face.framing
    cf = CropFramer(fr, 1920, 1080)
    for _ in range(60):
        b = cf.update(np.array([1000.0, 300.0]), 80.0)
    w, h = b[2] - b[0], b[3] - b[1]
    assert w / h == pytest.approx(16 / 9, rel=1e-3) and h == pytest.approx(320, rel=0.05)
    assert (b[0] + b[2]) / 2 == pytest.approx(1000, abs=2)
    assert (300 - b[1]) / h == pytest.approx(fr.head_y, abs=0.03)
    for _ in range(60):
        b = cf.update(np.array([1900.0, 20.0]), 80.0)              # 모서리 → 프레임 안으로 밀림
    assert b[0] >= 0 and b[1] >= 0 and b[2] <= 1920 + 1e-6 and b[3] <= 1080 + 1e-6
    for _ in range(400):
        b = cf.update(None, None)
    assert b[3] - b[1] == pytest.approx(1080, rel=0.02)


def test_crop_framer_min_height():
    cf = CropFramer(load_config().face.framing, 1920, 1080)
    for _ in range(100):
        b = cf.update(np.array([960.0, 540.0]), 5.0)                # 아주 먼 사람
    assert b[3] - b[1] >= 0.25 * 1080 - 1


def test_put_text_korean_draws_pixels():
    img = np.zeros((60, 400, 3), np.uint8)
    put_text(img, "정상 추적", (5, 45), 30, (0, 255, 0))
    assert img[..., 1].sum() > 0
    img2 = np.zeros((60, 400, 3), np.uint8)
    put_text(img2, "OK", (5, 45), 30, (0, 255, 0))
    assert img2.sum() > 0


def test_suggestion_ignores_short_lived_and_low_score_tracks():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    from step5_face_view import TrackAges, suggested
    from robocam.vision.head import HeadEstimate
    heads = {1: HeadEstimate(np.array([0, 0]), 60, "face", "front", 0.9),
             2: HeadEstimate(np.array([0, 0]), 200, "face", "front", 0.9)}   # 2 가 더 크지만 방금 나타남
    ages = {1: 30, 2: 1}
    assert suggested(heads, ages, 15) == 1
    assert suggested(heads, {1: 30, 2: 30}, 15, {1: 0.9, 2: 0.3}, 0.5) == 1
    assert suggested(heads, {1: 3, 2: 1}, 15) is None
    ta = TrackAges()

    class T:
        def __init__(self, i):
            self.track_id = i
    ta.update([T(1), T(2)])
    assert ta.update([T(1)]) == {1: 2}
