"""화면 번호·클릭 위치 → track_id 변환. 번호는 화면 왼쪽부터 1, 2, 3 ..."""
from __future__ import annotations

from typing import Optional

from ..types import Track


def display_order(tracks: list[Track]) -> list[Track]:
    return sorted(tracks, key=lambda t: (t.box_cam[0] + t.box_cam[2]) / 2)


def track_by_number(tracks: list[Track], n: int) -> Optional[int]:
    order = display_order(tracks)
    return order[n - 1].track_id if 1 <= n <= len(order) else None


def track_at_point(tracks: list[Track], x: float, y: float) -> Optional[int]:
    """점을 포함하는 박스 중 가장 작은 것 (앞에 있는 사람일 가능성이 높음)."""
    hits = [(float((t.box_cam[2] - t.box_cam[0]) * (t.box_cam[3] - t.box_cam[1])), t.track_id)
            for t in tracks if t.box_cam[0] <= x <= t.box_cam[2] and t.box_cam[1] <= y <= t.box_cam[3]]
    return min(hits)[1] if hits else None


def parse_select_at(spec: str) -> tuple[float, str, tuple]:
    """'12.5:3' → (12.5, 'number', (3,)), '12.5:0.4,0.6' → (12.5, 'point_frac', (0.4, 0.6))."""
    t, what = spec.split(":", 1)
    if "," in what:
        x, y = (float(v) for v in what.split(","))
        return float(t), "point_frac", (x, y)
    return float(t), "number", (int(what),)


def resolve(tracks: list[Track], kind: str, args: tuple, shape) -> Optional[int]:
    if kind == "number":
        return track_by_number(tracks, args[0])
    h, w = shape[:2]
    return track_at_point(tracks, args[0] * w, args[1] * h)

