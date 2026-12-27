"""Centralized dataset paths and schema configuration for WorldForge AI/ML."""

from pathlib import Path
import numpy as np

AI_ML_DIR = Path(__file__).resolve().parent
DATASET_DIR = AI_ML_DIR / "dataset"
SAMPLE_EPISODE_PATH = AI_ML_DIR / "sample_episode.npz"

EXPECTED_EPISODES = 10
DEFAULT_FRAMES_PER_EPISODE = 10
FRAME_HEIGHT = 64
FRAME_WIDTH = 64
FRAME_CHANNELS = 3
FRAME_SHAPE = (FRAME_HEIGHT, FRAME_WIDTH, FRAME_CHANNELS)
FRAME_DTYPE = np.uint8

ACTION_DTYPE = np.int64
VALID_ACTION_IDS = (0, 1, 2, 3, 4)


def get_episode_paths(dataset_dir: Path = DATASET_DIR) -> list[Path]:
    """Return sorted episode_*.npz paths in the dataset directory."""
    return sorted(Path(dataset_dir).glob("episode_*.npz"))
