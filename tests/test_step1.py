"""1단계 단위 테스트. 카메라·GPU 없이 실행된다."""
import threading
import time

import cv2
import numpy as np
import pytest

from robocam.capture import LatestSlot, SyntheticSource, VideoFileSource, make_source
from robocam.capture.controls import ControlBackend, ControlInfo, apply_controls
from robocam.config import load_config
from robocam.latency import LatencyRecorder, percentile_stats
from robocam.types import Frame, now


# ---------------------------------------------------------------- config
def test_config_defaults_and_override():
    cfg = load_config(overrides=["camera.width=1280", "source.kind=synthetic"])
    assert cfg.camera.width == 1280
    assert cfg.source.kind == "synthetic"
    assert cfg.robot.enable_motion is False                 # 기본 dry-run
    assert all(v is None for v in cfg.robot.joint_limits_deg.values())  # 한계 미설정 → 실구동 금지 조건


def test_config_rejects_unknown_key():
    with pytest.raises(KeyError):
        load_config(overrides=["camera.widht=1280"])


# ---------------------------------------------------------------- latency
def test_percentiles_match_numpy():
    rng = np.random.default_rng(0)
    vals = rng.exponential(10, 5000)
    s = percentile_stats(vals)
    assert s["p95"] == pytest.approx(np.percentile(vals, 95))
    assert s["max"] == pytest.approx(vals.max())


def test_recorder_window_and_alltime_max():
    lat = LatencyRecorder(window=10)
    lat.record("a", 1.0)              # 1000 ms, 곧 창 밖으로 밀려남
    for _ in range(20):
        lat.record("a", 0.001)
    s = lat.summary()["a"]
    assert s["count"] == 10 and s["total_count"] == 21
    assert s["max"] == pytest.approx(1.0)
    assert s["max_all_time"] == pytest.approx(1000.0)


def test_stage_context_manager():
    lat = LatencyRecorder()
    with lat.stage("sleep"):
        time.sleep(0.02)
    assert lat.summary()["sleep"]["mean"] >= 19


# ---------------------------------------------------------------- LatestSlot
def _frame(i):
    return Frame(frame_id=i, t_capture=now(), image=np.zeros((2, 2, 3), np.uint8))


def test_slot_keeps_only_latest_and_counts_drops():
    s = LatestSlot()
    for i in range(5):
        s.publish(_frame(i))
    f = s.get(after_id=-1, timeout=0)
    assert f.frame_id == 4
    assert s.dropped == 4 and s.delivered == 1
    assert s.get(after_id=4, timeout=0.01) is None      # 새 프레임 없음


def test_slot_blocks_until_new_frame():
    s = LatestSlot()
    s.publish(_frame(0))
    got = {}

    def reader():
        got["f"] = s.get(after_id=0, timeout=1.0)
    t = threading.Thread(target=reader)
    t.start()
    time.sleep(0.05)
    s.publish(_frame(1))
    t.join()
    assert got["f"].frame_id == 1


def test_slot_close_unblocks():
    s = LatestSlot()
    t0 = now()
    threading.Timer(0.05, s.close).start()
    assert s.get(timeout=2.0) is None
    assert now() - t0 < 1.0


# ---------------------------------------------------------------- sources
def test_synthetic_step_is_deterministic():
    a = SyntheticSource(320, 240, 30, 4, seed=1, mode="step", n_frames=10).start()
    b = SyntheticSource(320, 240, 30, 4, seed=1, mode="step", n_frames=10).start()
    for _ in range(10):
        fa, fb = a.read(), b.read()
        assert fa.frame_id == fb.frame_id
        assert np.array_equal(fa.image, fb.image)
        assert len(fa.meta["people"]) == 4
    assert a.read() is None and a.health().ended


def test_realtime_slow_consumer_gets_fresh_frames():
    """소비자가 느려도 받는 프레임의 나이는 한 프레임 주기 정도로 유지되어야 한다 (큐 누적 없음)."""
    src = SyntheticSource(320, 240, fps=60, n_people=2, mode="realtime").start()
    ages, last = [], -1
    try:
        for _ in range(15):
            f = src.read(after_id=last, timeout=1.0)
            ages.append(now() - f.t_capture)
            last = f.frame_id
            time.sleep(0.06)                  # 60fps 소스보다 훨씬 느린 소비자
    finally:
        src.stop()
    assert src.health().dropped > 20
    assert np.median(ages) < 1 / 60 + 0.01


@pytest.fixture
def video_file(tmp_path):
    p = tmp_path / "t.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
    for i in range(45):
        img = np.full((120, 160, 3), i * 5, np.uint8)
        w.write(img)
    w.release()
    return p


def test_video_step_mode_reads_every_frame_in_order(video_file):
    src = VideoFileSource(video_file, mode="step").start()
    ids, ts = [], []
    while (f := src.read()) is not None:
        ids.append(f.frame_id)
        ts.append(f.source_ts)
    src.stop()
    assert ids == list(range(45))
    assert ts[1] == pytest.approx(1 / 30)


def test_video_realtime_mode_paces_at_fps(video_file):
    src = VideoFileSource(video_file, mode="realtime").start()
    t0, last, n = now(), -1, 0
    while (f := src.read(after_id=last, timeout=1.0)) is not None:
        last, n = f.frame_id, n + 1
    dt = now() - t0
    src.stop()
    assert 1.3 < dt < 2.0                     # 45프레임 / 30fps = 1.5 s
    assert n >= 40


def test_make_source_from_config():
    cfg = load_config(overrides=["source.kind=synthetic", "source.video.mode=step"])
    src = make_source(cfg)
    assert isinstance(src, SyntheticSource) and src.mode == "step"


# ---------------------------------------------------------------- camera controls
class FakeBackend(ControlBackend):
    name = "fake"

    def __init__(self, ignore=()):
        self.values = {"auto_exposure": 3, "exposure_time_absolute": 300}
        self.calls = []
        self.ignore = set(ignore)

    def available(self):
        return {"auto_exposure": ControlInfo("auto_exposure", "menu", 0, 3, 3),
                "exposure_time_absolute": ControlInfo("exposure_time_absolute", "int", 3, 2047, 300)}

    def get(self, name):
        return self.values.get(name)

    def set(self, name, value):
        self.calls.append(name)
        if name not in self.ignore:
            self.values[name] = value
        return None


def test_controls_auto_switch_applied_first():
    b = FakeBackend()
    res = apply_controls(b, {"exposure_time_absolute": 100, "auto_exposure": 1})
    assert b.calls == ["auto_exposure", "exposure_time_absolute"]
    assert all(r.status == "ok" for r in res)


def test_controls_report_mismatch_unsupported_range():
    b = FakeBackend(ignore={"exposure_time_absolute"})
    res = {r.name: r for r in apply_controls(
        b, {"exposure_time_absolute": 100, "focus_absolute": 5, "auto_exposure": 9,
            "gain": None})}
    assert res["exposure_time_absolute"].status == "mismatch"
    assert res["focus_absolute"].status == "unsupported"
    assert res["auto_exposure"].status == "error"          # 범위 밖
    assert res["gain"].status == "skipped"
