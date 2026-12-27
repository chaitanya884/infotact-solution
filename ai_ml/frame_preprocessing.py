"""Frame validation and normalization utilities for WorldForge RGB episodes."""

import numpy as np
from dataset_config import FRAME_CHANNELS, FRAME_DTYPE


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
