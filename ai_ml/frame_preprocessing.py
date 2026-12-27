"""Frame validation, normalization, and RGB resizing utilities for WorldForge."""

import numpy as np
from dataset_config import FRAME_CHANNELS, FRAME_DTYPE, FRAME_HEIGHT, FRAME_WIDTH


def validate_rgb_uint8(frames: np.ndarray) -> np.ndarray:
    """Validate that frames is a 4D (T, H, W, 3) uint8 RGB array."""
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[-1] != FRAME_CHANNELS:
        raise ValueError(f"Expected (T, H, W, 3) RGB frames, got {arr.shape}")
    if arr.dtype != FRAME_DTYPE:
        raise TypeError(f"Expected uint8 frames, got {arr.dtype}")
    return arr


def normalize_frames(frames: np.ndarray) -> np.ndarray:
    """Normalize uint8 RGB frames from [0, 255] to float32 [0.0, 1.0]."""
    validated = validate_rgb_uint8(frames)
    return validated.astype(np.float32) / 255.0


def denormalize_frames(frames: np.ndarray) -> np.ndarray:
    """Convert float [0.0, 1.0] RGB frames back to uint8 [0, 255]."""
    arr = np.asarray(frames, dtype=np.float32)
    clipped = np.clip(np.rint(arr * 255.0), 0, 255)
    return clipped.astype(FRAME_DTYPE)


def resize_frame_rgb(frame: np.ndarray, target_height: int = FRAME_HEIGHT, target_width: int = FRAME_WIDTH) -> np.ndarray:
    """Resize a single (H, W, 3) uint8 RGB frame using nearest-neighbor sampling."""
    if frame.ndim != 3 or frame.shape[-1] != FRAME_CHANNELS:
        raise ValueError(f"Expected (H, W, 3) frame, got {frame.shape}")
    if frame.dtype != FRAME_DTYPE:
        raise TypeError(f"Expected uint8 frame, got {frame.dtype}")
    src_h, src_w, _ = frame.shape
    if src_h == target_height and src_w == target_width:
        return frame.copy()
    row_idx = (np.arange(target_height) * src_h // target_height).astype(np.int64)
    col_idx = (np.arange(target_width) * src_w // target_width).astype(np.int64)
    return frame[row_idx[:, None], col_idx[None, :], :].astype(FRAME_DTYPE)


def resize_frames_rgb(frames: np.ndarray, target_height: int = FRAME_HEIGHT, target_width: int = FRAME_WIDTH) -> np.ndarray:
    """Resize a batch of (T, H, W, 3) uint8 RGB frames."""
    validated = validate_rgb_uint8(frames)
    return np.stack([resize_frame_rgb(f, target_height, target_width) for f in validated])


def to_worldforge_rgb64(frames: np.ndarray) -> np.ndarray:
    """Resize arbitrary (T, H, W, 3) uint8 RGB frames to WorldForge (T, 64, 64, 3) uint8."""
    return resize_frames_rgb(frames, FRAME_HEIGHT, FRAME_WIDTH)
