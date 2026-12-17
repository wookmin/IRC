"""영상 녹화기: 별도 스레드에서 인코딩해 제어 루프를 막지 않는다.

- 실제 시간 동기: 프레임마다 촬영 시각을 받아, 고정 fps 영상에서 그 시각에 해당하는 칸까지 같은 프레임을
  반복해 채운다(빠진 칸은 직전 프레임). 그래서 실제 처리 속도가 28Hz 여도 영상 길이 = 실제 경과 시간.
- 큐가 가득 차면(디스크·인코딩이 밀리면) 새 프레임을 버리고 dropped 로 센다. 제어는 절대 기다리지 않는다.
- 옆에 <이름>.frames.csv 로 (영상 프레임 번호, 원본 frame_id, 촬영 시각) 을 남겨 로그와 맞춰 볼 수 있다.
"""
from __future__ import annotations

import csv
import logging
import queue
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoRecorder:
    def __init__(self, path: str | Path, fps: float = 30.0, max_queue: int = 60):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.dropped = 0
        self.written = 0
        self._writer: Optional[cv2.VideoWriter] = None
        self._t0: Optional[float] = None
        self._last: Optional[np.ndarray] = None
        self._th = threading.Thread(target=self._run, name=f"rec-{self.path.stem}", daemon=True)
        self._th.start()

    def write(self, image: np.ndarray, t: float, frame_id: int = -1) -> None:
        """image 는 호출 뒤 바뀌어도 되도록 이쪽에서 복사하지 않는다: 호출자가 새 배열을 넘길 것."""
        try:
            self.q.put_nowait((image, t, frame_id))
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        idx_f = open(self.path.with_suffix(".frames.csv"), "w", newline="")
        idx = csv.writer(idx_f)
        idx.writerow(["video_frame", "frame_id", "t_capture"])
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                img, t, fid = item
                if self._writer is None:
                    h, w = img.shape[:2]
                    self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    if not self._writer.isOpened():
                        log.error("녹화 파일을 열 수 없음: %s", self.path)
                        return
                    self._t0 = t
                target = int(round((t - self._t0) * self.fps)) + 1     # 이 프레임까지 채워야 할 영상 칸 수
                if target <= self.written:                              # 같은 칸에 두 장 → 앞 장만
                    continue
                while self.written < target - 1 and self._last is not None:
                    self._writer.write(self._last)                      # 빠진 칸은 직전 프레임 반복
                    self.written += 1
                self._writer.write(img)
                idx.writerow([self.written, fid, f"{t:.4f}"])
                self.written += 1
                self._last = img
        finally:
            idx_f.close()
            if self._writer is not None:
                self._writer.release()

    def close(self, timeout: float = 30.0) -> None:
        self.q.put(None)
        self._th.join(timeout)
        if self._th.is_alive():
            log.warning("녹화 마무리가 %ss 안에 끝나지 않음: %s", timeout, self.path)
        dur = self.written / self.fps
        log.info("녹화 저장: %s (%.1fs, %d칸, 버린 프레임 %d)", self.path, dur, self.written, self.dropped)
