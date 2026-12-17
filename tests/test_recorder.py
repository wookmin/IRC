"""녹화기: 실제 시간 동기(빠진 칸 채움, 같은 칸 중복 제거), 큐 가득 참 시 버림."""
import csv

import cv2
import numpy as np

from robocam.recorder import VideoRecorder


def _img(v):
    return np.full((64, 96, 3), v, np.uint8)


def test_real_time_sync(tmp_path):
    r = VideoRecorder(tmp_path / "a.mp4", fps=10)
    # 0.0, 0.1 정상 / 0.32 (한 칸 빠짐) / 0.34 (같은 칸 → 버림) / 1.0
    for t, v in [(0.0, 0), (0.1, 50), (0.32, 100), (0.34, 150), (1.0, 200)]:
        r.write(_img(v), 100.0 + t, int(v))
    r.close()
    assert r.written == 11                      # 0~1.0 초 @10fps = 11칸
    cap = cv2.VideoCapture(str(tmp_path / "a.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 11
    rows = list(csv.DictReader(open(tmp_path / "a.frames.csv")))
    assert [int(x["frame_id"]) for x in rows] == [0, 50, 100, 200]
    assert [int(x["video_frame"]) for x in rows] == [0, 1, 3, 10]


def test_drops_when_queue_full(tmp_path):
    r = VideoRecorder(tmp_path / "b.mp4", fps=10, max_queue=1)
    r._th = None                                 # 소비 스레드 없이 큐만 채움
    import queue
    r.q = queue.Queue(maxsize=1)
    r.write(_img(1), 0.0)
    r.write(_img(2), 0.1)
    assert r.dropped == 1
