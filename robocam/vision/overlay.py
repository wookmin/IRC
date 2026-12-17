"""오버레이 글자. cv2.putText 는 한글을 못 그리므로(???), 한글이 있으면 PIL + CJK 글꼴로 그린다."""
from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np

_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
]


@functools.lru_cache(maxsize=8)
def _font(size: int):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return None


def put_text(img: np.ndarray, text: str, org: tuple[int, int], size: int, color: tuple[int, int, int],
             thickness: int = 2) -> None:
    """org = 글자 아래쪽 기준선 왼쪽 (cv2.putText 와 같음). size = 글자 높이 px."""
    if text.isascii() or _font(size) is None:
        if not text.isascii():
            text = text.encode("ascii", "replace").decode()
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size / 30, color, thickness)
        return
    from PIL import Image, ImageDraw
    x, y = org
    top = max(y - int(size * 1.15), 0)
    bottom = min(y + int(size * 0.35), img.shape[0])
    if bottom <= top:
        return
    roi = img[top:bottom]
    pil = Image.fromarray(roi[:, :, ::-1])
    ImageDraw.Draw(pil).text((x, y - top - size), text, font=_font(size), fill=tuple(int(c) for c in color[::-1]))
    img[top:bottom] = np.asarray(pil)[:, :, ::-1]
