"""Video and frame-sequence extraction pipeline for WorldForge (64x64x3 uint8 RGB)."""

from pathlib import Path
from typing import Iterable
import numpy as np

from dataset_config import DEFAULT_FRAMES_PER_EPISODE, FRAME_DTYPE
from frame_preprocessing import to_worldforge_rgb64


def extract_frames_from_sequence(
    frames_iter: Iterable[np.ndarray],
    target_frames: int = DEFAULT_FRAMES_PER_EPISODE,
) -> np.ndarray:
    """Sample `target_frames` evenly from an RGB frame sequence and resize to 64x64x3 uint8."""
    if target_frames <= 0:
        raise ValueError("target_frames must be positive")
    raw_frames = [np.asarray(f) for f in frames_iter]
    if len(raw_frames) < target_frames:
        raise ValueError(f"Need at least {target_frames} frames, got {len(raw_frames)}")

    indices = np.linspace(0, len(raw_frames) - 1, num=target_frames, dtype=np.int64)
    sampled = np.stack([raw_frames[int(i)] for i in indices]).astype(FRAME_DTYPE)
    return to_worldforge_rgb64(sampled)


def extract_frames_from_video(
    video_path: Path,
    target_frames: int = DEFAULT_FRAMES_PER_EPISODE,
) -> np.ndarray:
    """Read frames from an actual video file (requires opencv-python) and resize to 64x64x3 uint8."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("opencv-python (cv2) is required to read video files") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Unable to open video file: {video_path}")
    bgr_frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            bgr_frames.append(frame[:, :, ::-1])
    finally:
        cap.release()
    return extract_frames_from_sequence(bgr_frames, target_frames=target_frames)
