"""영상 파일 소스."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .indexed import IndexedSource


class VideoFileSource(IndexedSource):
    name = "video"

    def __init__(self, path: str | Path, mode: str = "realtime", loop: bool = False):
        super().__init__(mode=mode, loop=loop)
        self.path = str(path)
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps = 30.0
        self._n = 0

    def _open(self) -> None:
        if not Path(self.path).exists():
            raise FileNotFoundError(self.path)
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"영상 열기 실패: {self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps if fps and fps > 0 else 30.0
        self._n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _rewind(self) -> None:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _next(self) -> Optional[tuple[np.ndarray, float, dict]]:
        pos = self._cap.get(cv2.CAP_PROP_POS_FRAMES)
        ok, img = self._cap.read()
        if not ok:
            return None
        return img, pos / self._fps, {"file_frame": int(pos)}

    @property
    def fps(self) -> float:
        return self._fps

    def info(self) -> dict:
        return {"path": self.path, "mode": self.mode, "fps": self._fps, "frame_count": self._n,
                "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self._cap else None,
                "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self._cap else None}
