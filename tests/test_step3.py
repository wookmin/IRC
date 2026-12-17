"""3단계 식별기 테스트. GPU 없이 HSV 특징만으로, 색 블록 사람을 그려 시나리오를 재현한다."""
import numpy as np
import pytest

from robocam.config import load_config
from robocam.identity.features import HsvExtractor, iou_matrix
from robocam.identity.gallery import Gallery, NegativeBank, Sample, Scorer
from robocam.identity.identifier import TargetIdentifier
from robocam.identity.motion import PointKalman
from robocam.identity.select import parse_select_at, track_at_point, track_by_number
from robocam.types import IdentityStatus, Track

CFG = load_config()
DT = 1 / 30

# BGR 상의, 하의
RED_BLUE = ((40, 40, 210), (150, 60, 30))
GREEN_BLUE = ((40, 190, 40), (150, 60, 30))
YELLOW_GRAY = ((30, 210, 220), (90, 90, 90))


def scene(people, shape=(720, 1280)):
    """people: [(x_center, (top, bottom))] → 이미지, 박스 목록."""
    rng = np.random.default_rng(0)
    img = np.full((*shape, 3), 128, np.uint8)
    boxes = []
    for cx, (top, bot) in people:
        x1, x2, y1, y2 = int(cx - 40), int(cx + 40), 200, 520
        img[y1:y1 + 50, x1:x2] = (180, 200, 230)                       # 얼굴
        img[y1 + 50:y1 + 160, x1:x2] = top
        img[y1 + 160:y2, x1:x2] = bot
        noise = rng.integers(-12, 12, (y2 - y1, x2 - x1, 3))
        img[y1:y2, x1:x2] = np.clip(img[y1:y2, x1:x2].astype(int) + noise, 0, 255)
        boxes.append(np.array([x1, y1, x2, y2], np.float32))
    return img, boxes


def tracks_of(ids, boxes):
    return [Track(track_id=i, box_cam=b, score=0.9, frame_id=0, t_capture=0.0) for i, b in zip(ids, boxes)]


def make():
    return TargetIdentifier(CFG.identity, [HsvExtractor()])


def run(ident, people, ids, t, n=1, cut_first=False):
    res = None
    for k in range(n):
        img, boxes = scene(people)
        res = ident.update(tracks_of(ids, boxes), img, t[0], 0, scene_cut=(cut_first and k == 0))
        t[0] += DT
    return res


def register_red(ident, t, people=None, ids=None):
    people = people or [(300, RED_BLUE), (700, GREEN_BLUE), (1000, YELLOW_GRAY)]
    ids = ids or [1, 2, 3]
    ident.request_select(1, t[0])
    r = run(ident, people, ids, t)
    assert r.status == IdentityStatus.CONFIRMED and r.track_id == 1
    run(ident, people, ids, t, n=40)            # 초기 샘플 수집
    return r


# ---------------------------------------------------------------- 선택·등록
def test_selection_deferred_while_overlapping_then_registers():
    ident, t = make(), [0.0]
    ident.request_select(1, t[0])
    r = run(ident, [(300, RED_BLUE), (330, GREEN_BLUE)], [1, 2], t)       # 겹침
    assert r.status == IdentityStatus.PENDING and not ident.has_target
    r = run(ident, [(300, RED_BLUE), (700, GREEN_BLUE)], [1, 2], t)       # 분리
    assert r.status == IdentityStatus.CONFIRMED and ident.has_target
    assert any(e.startswith("registered") for e in r.events)


def test_selection_cancelled_after_timeout():
    ident, t = make(), [0.0]
    ident.request_select(1, t[0])
    r = run(ident, [(300, RED_BLUE), (330, GREEN_BLUE)], [1, 2], t, n=int(4 / DT))
    assert r.status == IdentityStatus.NONE and not ident.has_target


def test_lookalike_not_added_to_negatives():
    ident, t = make(), [0.0]
    ident.request_select(1, t[0])
    r = run(ident, [(300, RED_BLUE), (700, GREEN_BLUE), (1000, RED_BLUE)], [1, 2, 3], t)
    assert "lookalike:3" in r.events
    assert set(ident.neg.people) == {"t2"}


# ---------------------------------------------------------------- 정상 추적·ID 뒤바뀜
RED_BLUE_DIM = ((25, 25, 110), (80, 35, 18))     # 조명이 어두워진 같은 사람 (HSV 유사도 약 0.90)


def test_normal_tracking_keeps_confirmed_and_dedups_gallery():
    ident, t = make(), [0.0]
    register_red(ident, t)
    r = run(ident, [(320, RED_BLUE), (700, GREEN_BLUE), (1000, YELLOW_GRAY)], [1, 2, 3], t, n=30)
    assert r.status == IdentityStatus.CONFIRMED and r.track_id == 1
    assert len(ident.target) == 1                 # 같은 모습은 중복이라 추가하지 않음
    r = run(ident, [(320, RED_BLUE_DIM), (700, GREEN_BLUE), (1000, YELLOW_GRAY)], [1, 2, 3], t, n=30)
    assert r.status == IdentityStatus.CONFIRMED and r.track_id == 1
    assert len(ident.target) == 2                 # 조명이 바뀐 모습은 새 샘플로 추가


def test_tracker_id_swap_is_detected_and_corrected():
    """추적기가 대상 track_id 를 다른 사람에게 붙여도(뒤바뀜) 외형 검증으로 철회하고 진짜 대상을 다시 잡는다."""
    ident, t = make(), [0.0]
    register_red(ident, t)
    # 이제 id 1 은 초록 사람, 빨강은 새 id 7
    swapped = [(700, RED_BLUE), (300, GREEN_BLUE), (1000, YELLOW_GRAY)]
    events, final = [], None
    for _ in range(60):
        final = run(ident, swapped, [7, 1, 3], t)
        events += final.events
    assert any(e.startswith("swap_suspected") for e in events)
    assert final.status == IdentityStatus.CONFIRMED and final.track_id == 7


def test_single_dissimilar_candidate_is_not_confirmed():
    """후보가 하나뿐이어도 절대 유사도를 검증한다: 다른 사람 하나만 남으면 확정하지 않는다."""
    ident, t = make(), [0.0]
    register_red(ident, t)
    statuses = [run(ident, [(320, GREEN_BLUE)], [2], t).status for _ in range(60)]
    assert IdentityStatus.CONFIRMED not in statuses
    assert statuses[-1] == IdentityStatus.LOST


# ---------------------------------------------------------------- 겹침
def test_occlusion_then_reconfirm_correct_person():
    ident, t = make(), [0.0]
    register_red(ident, t, [(300, RED_BLUE), (700, GREEN_BLUE)], [1, 2])
    r = run(ident, [(300, RED_BLUE), (340, GREEN_BLUE)], [1, 2], t, n=10)
    assert r.status == IdentityStatus.OCCLUDED
    # 분리되면서 추적기가 id 를 바꿔 붙임: 빨강=2, 초록=1
    final = None
    for _ in range(30):
        final = run(ident, [(250, GREEN_BLUE), (420, RED_BLUE)], [1, 2], t)
    assert final.status == IdentityStatus.CONFIRMED and final.track_id == 2


def test_ambiguous_lookalikes_hold_instead_of_guessing():
    """같은 의상 두 사람이 겹쳤다 갈라지면 외형으로 구분 불가 → 잘못 고르지 않고 보류."""
    ident, t = make(), [0.0]
    register_red(ident, t, [(300, RED_BLUE), (900, GREEN_BLUE)], [1, 2])
    run(ident, [(300, RED_BLUE), (340, RED_BLUE), (900, GREEN_BLUE)], [1, 5, 2], t, n=5)
    statuses = [run(ident, [(260, RED_BLUE), (420, RED_BLUE), (900, GREEN_BLUE)], [8, 9, 2], t).status
                for _ in range(30)]
    assert IdentityStatus.CONFIRMED not in statuses


# ---------------------------------------------------------------- 장면 전환
def test_scene_cut_keeps_gallery_and_reacquires_anywhere():
    ident, t = make(), [0.0]
    register_red(ident, t)
    gal = len(ident.target)
    r = run(ident, [(1100, RED_BLUE), (200, GREEN_BLUE), (600, YELLOW_GRAY)], [11, 12, 13], t, n=1, cut_first=True)
    assert "scene_cut" in r.events and len(ident.target) == gal and not ident.kf.valid or r.status != IdentityStatus.CONFIRMED
    final = None
    for _ in range(20):
        final = run(ident, [(1100, RED_BLUE), (200, GREEN_BLUE), (600, YELLOW_GRAY)], [11, 12, 13], t)
    assert final.status == IdentityStatus.CONFIRMED and final.track_id == 11


def test_gate_excludes_far_candidates_shortly_after_loss():
    ident, t = make(), [0.0]
    register_red(ident, t, [(300, RED_BLUE), (700, GREEN_BLUE)], [1, 2])
    r = run(ident, [(1200, RED_BLUE), (700, GREEN_BLUE)], [9, 2], t)   # 멀리서 같은 외형이 갑자기 나타남
    assert r.status != IdentityStatus.CONFIRMED
    assert 9 not in {c.track_id for c in r.candidates}                  # 게이트 밖이라 후보 아님


# ---------------------------------------------------------------- 갤러리·칼만·선택 유틸
def _s(v, t, pinned=False):
    return Sample({"hsv": np.asarray(v, np.float32)}, t, 1.0, pinned)


def test_gallery_keeps_pinned_and_limits_size():
    g = Gallery(3)
    g.add(_s([1, 0], 0, pinned=True))
    for i in range(10):
        g.add(_s([0, 1], i + 1))
    assert len(g) == 3 and g.samples[0].pinned


def test_negative_bank_evicts_lru_but_keeps_pinned():
    nb = NegativeBank(max_people=2, max_per_person=3)
    nb.add("a", _s([1, 0], 0), pinned=True)
    nb.add("b", _s([0, 1], 1))
    nb.add("c", _s([0, 1], 2))
    assert set(nb.people) == {"a", "c"}


def test_scorer_topk():
    g = Gallery(10)
    for v in ([1, 0], [0.8, 0.6], [0, 1]):
        g.add(_s(v, 0))
    sc = Scorer({"hsv": 1.0}, "topk", 2)
    assert sc.score({"hsv": np.array([[1, 0]], np.float32)}, g)[0] == pytest.approx(0.9)


def test_kalman_predicts_constant_velocity():
    kf = PointKalman(accel_noise=100, meas_noise=1)
    for k in range(30):
        kf.update(np.array([100 + 300 * k * DT, 200]), k * DT)
    p = kf.position(29 * DT + 0.5)
    assert p[0] == pytest.approx(100 + 300 * (29 * DT + 0.5), abs=10)


def test_select_helpers():
    _, boxes = scene([(900, RED_BLUE), (300, GREEN_BLUE)])
    trs = tracks_of([5, 6], boxes)
    assert track_by_number(trs, 1) == 6 and track_by_number(trs, 2) == 5 and track_by_number(trs, 3) is None
    assert track_at_point(trs, 900, 300) == 5 and track_at_point(trs, 600, 300) is None
    assert parse_select_at("10:0.5,0.6") == (10.0, "point_frac", (0.5, 0.6))
    assert parse_select_at("3:2") == (3.0, "number", (2,))
    assert iou_matrix(boxes[0][None], boxes[0][None])[0, 0] == pytest.approx(1.0)
