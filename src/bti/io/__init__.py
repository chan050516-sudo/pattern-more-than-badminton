"""Video I/O utilities built on PyAV for exact PTS and frame indexing."""

from bti.io.video_reader import FrameInfo, VideoMetadata, inspect_video, extract_frame_windows

__all__ = [
    "FrameInfo",
    "VideoMetadata",
    "extract_frame_windows",
    "inspect_video",
]
