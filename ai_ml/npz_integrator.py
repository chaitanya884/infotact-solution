"""NPZ episode integration utilities preserving WorldForge (T, 64, 64, 3) uint8 + (T,) int64."""

import shutil
from pathlib import Path
import numpy as np

from action_utils import validate_actions
from dataset_config import ACTION_DTYPE
from frame_preprocessing import to_worldforge_rgb64


def build_episode_arrays(frames: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and standardize frames (T, 64, 64, 3) uint8 and actions (T,) int64."""
    std_frames = to_worldforge_rgb64(frames)
    std_actions = validate_actions(np.asarray(actions, dtype=ACTION_DTYPE))
    if len(std_frames) != len(std_actions):
        raise ValueError(f"Frame count {len(std_frames)} != action count {len(std_actions)}")
    return std_frames, std_actions


def save_integrated_episode(
    output_path: Path,
    frames: np.ndarray,
    actions: np.ndarray,
    overwrite: bool = False,
    backup: bool = True,
) -> Path:
    """Save standardized frames and actions to compressed .npz with optional .bak backup."""
    output_path = Path(output_path)
    std_frames, std_actions = build_episode_arrays(frames, actions)

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing episode: {output_path}")
        if backup:
            backup_path = output_path.with_suffix(".npz.bak")
            shutil.copy2(output_path, backup_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, frames=std_frames, actions=std_actions)
    return output_path
