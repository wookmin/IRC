from .base import FrameSource, LatestSlot, SourceHealth
from .camera import CameraSource
from .synthetic import SyntheticSource
from .video_file import VideoFileSource


def make_source(cfg) -> FrameSource:
    """설정의 source.kind 에 맞는 소스를 만든다 (아직 start 하지 않음)."""
    kind = cfg.source.kind
    if kind == "camera":
        return CameraSource(cfg.camera)
    if kind == "video":
        v = cfg.source.video
        if not v.path:
            raise ValueError("source.video.path 가 비어 있습니다")
        return VideoFileSource(v.path, mode=v.mode, loop=v.loop)
    if kind == "synthetic":
        s = cfg.source.synthetic
        return SyntheticSource(s.width, s.height, s.fps, s.n_people, s.seed,
                               mode=cfg.source.video.mode)
    raise ValueError(f"알 수 없는 source.kind: {kind}")


__all__ = ["FrameSource", "LatestSlot", "SourceHealth", "CameraSource", "VideoFileSource",
           "SyntheticSource", "make_source"]
