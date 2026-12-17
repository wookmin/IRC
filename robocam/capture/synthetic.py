"""합성 영상 소스. 카메라·영상 없이 파이프라인을 돌려보기 위한 것.

방 배경 위에 TV 화면이 있고, 그 안에서 사람 모양 블롭들이 좌우로 움직이며 서로 교차한다.
일부는 같은 색(같은 의상)이다. 프레임 번호와 seed 만으로 결정되므로 재현 가능하다.
meta 에 정답(TV 모서리, 사람별 박스)을 넣어 이후 단계의 테스트에 쓴다.
YOLO 가 이 블롭을 사람으로 검출하지는 않으므로, 검출 이후 단계 테스트는 meta 의 정답 박스를 쓴다.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .indexed import IndexedSource

_COLORS = [(60, 60, 200), (60, 60, 200), (200, 120, 40), (40, 180, 40), (180, 40, 180),
           (40, 180, 200), (200, 200, 60), (120, 120, 120), (30, 30, 30)]


class SyntheticSource(IndexedSource):
    name = "synthetic"

    def __init__(self, width=1280, height=720, fps=30.0, n_people=5, seed=0,
                 mode="realtime", loop=False, n_frames: Optional[int] = None):
        super().__init__(mode=mode, loop=loop)
        self.w, self.h, self._fps = int(width), int(height), float(fps)
        self.n_frames = n_frames
        self._k = 0
        rng = np.random.default_rng(seed)
        self._people = [{
            "id": i,
            "color": _COLORS[i % len(_COLORS)],
            "x0": rng.uniform(0.15, 0.85),
            "amp": rng.uniform(0.05, 0.25),
            "freq": rng.uniform(0.05, 0.25),     # Hz
            "phase": rng.uniform(0, 2 * np.pi),
            "y": rng.uniform(0.55, 0.7),
            "height": rng.uniform(0.45, 0.6),
        } for i in range(n_people)]
        # TV 는 프레임의 약 75%, 약간 비스듬하게
        cx, cy, tw, th = self.w / 2, self.h / 2, self.w * 0.75, self.h * 0.75
        self.tv_corners = np.array([[cx - tw / 2, cy - th / 2 + 8], [cx + tw / 2, cy - th / 2],
                                    [cx + tw / 2 - 6, cy + th / 2], [cx - tw / 2 + 4, cy + th / 2 + 6]],
                                   dtype=np.float32)
        self._bg = self._room()

    def _room(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), (90, 100, 110), np.uint8)
        cv2.fillConvexPoly(img, self.tv_corners.astype(np.int32), (20, 20, 20))
        return img

    def _open(self) -> None:
        self._k = 0

    def _close(self) -> None:
        pass

    def _rewind(self) -> None:
        self._k = 0

    @property
    def fps(self) -> float:
        return self._fps

    def _tv_to_cam(self, u: float, v: float) -> tuple[float, float]:
        tl, tr, br, bl = self.tv_corners
        top = tl + (tr - tl) * u
        bot = bl + (br - bl) * u
        p = top + (bot - top) * v
        return float(p[0]), float(p[1])

    def _next(self):
        if self.n_frames is not None and self._k >= self.n_frames:
            return None
        t = self._k / self._fps
        img = self._bg.copy()
        tv_h = float(self.tv_corners[3][1] - self.tv_corners[0][1])
        people = []
        for p in self._people:
            u = p["x0"] + p["amp"] * np.sin(2 * np.pi * p["freq"] * t + p["phase"])
            u = float(np.clip(u, 0.05, 0.95))
            fx, fy = self._tv_to_cam(u, p["y"])           # 발 위치
            hh = p["height"] * tv_h
            ww = hh * 0.35
            box = [fx - ww / 2, fy - hh * 0.8, fx + ww / 2, fy + hh * 0.2]
            people.append({"id": p["id"], "box_cam": box, "depth": p["y"]})
        for q in sorted(people, key=lambda q: q["depth"]):  # 뒤(위)에 있는 사람부터 그려 가림 표현
            x1, y1, x2, y2 = map(int, q["box_cam"])
            col = self._people[q["id"]]["color"]
            head = int((x2 - x1) * 0.35)
            cv2.circle(img, ((x1 + x2) // 2, y1 + head), head, (150, 180, 220), -1)
            cv2.rectangle(img, (x1, y1 + 2 * head), (x2, y2), col, -1)
        cv2.putText(img, f"#{self._k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        meta = {"tv_corners_cam": self.tv_corners.tolist(), "people": people}
        self._k += 1
        return img, t, meta

    def info(self) -> dict:
        return {"width": self.w, "height": self.h, "fps": self._fps, "mode": self.mode,
                "n_people": len(self._people)}
