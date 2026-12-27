"""Reusable synthetic episode generator for WorldForge AI/ML."""

from pathlib import Path
import numpy as np

from dataset_config import (
    ACTION_DTYPE,
    DEFAULT_FRAMES_PER_EPISODE,
    FRAME_DTYPE,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    VALID_ACTION_IDS,
)


def generate_synthetic_frame(t: int, episode_number: int = 1) -> np.ndarray:
    """Render one 64x64x3 uint8 RGB synthetic landscape frame."""
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=FRAME_DTYPE)
    y_idx = np.arange(FRAME_HEIGHT)[:, None]
    frame[:, :, 0] = (100 + y_idx).astype(FRAME_DTYPE)
    frame[:, :, 1] = (150 + y_idx // 2).astype(FRAME_DTYPE)
    frame[:, :, 2] = 210

    for x in range(FRAME_WIDTH):
        hill = int(25 + 5 * np.sin(x / 8.0 + episode_number))
        frame[hill:, x] = [40, 130, 55]

    frame[43:53, :, :] = [30, 110, 210]

    sun_x = 8 + (t * 4) % 48
    sun_y = 12 + episode_number % 5
    yy, xx = np.ogrid[:FRAME_HEIGHT, :FRAME_WIDTH]
    sun_mask = ((xx - sun_x) ** 2 + (yy - sun_y) ** 2) <= 25
    frame[sun_mask] = [255, 220, 70]
    return frame


def generate_synthetic_episode(
    num_frames: int = DEFAULT_FRAMES_PER_EPISODE,
    episode_number: int = 1,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (frames, actions) arrays matching the WorldForge NPZ schema."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    rng = np.random.default_rng(seed)
    frames = np.stack([generate_synthetic_frame(t, episode_number) for t in range(num_frames)])
    actions = rng.choice(VALID_ACTION_IDS, size=num_frames).astype(ACTION_DTYPE)
    return frames, actions


def save_episode_npz(output_path: Path, frames: np.ndarray, actions: np.ndarray, overwrite: bool = False) -> Path:
    """Save a compressed NPZ episode without overwriting existing files unless overwrite=True."""
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing episode: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, frames=frames, actions=actions)
    return output_path
