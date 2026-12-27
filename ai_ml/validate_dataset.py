"""Validate WorldForge NPZ episode files against schema and value constraints."""

import sys
from pathlib import Path
import numpy as np

from dataset_config import (
    ACTION_DTYPE,
    DATASET_DIR,
    EXPECTED_EPISODES,
    FRAME_DTYPE,
    FRAME_SHAPE,
    VALID_ACTION_IDS,
    get_episode_paths,
)


def validate_episode(file_path: Path, expected_frames: int | None = None) -> tuple[bool, list[str]]:
    """Validate one WorldForge episode file and return (is_valid, errors)."""
    errors: list[str] = []
    try:
        with np.load(file_path, allow_pickle=False) as data:
            if not {"frames", "actions"}.issubset(data.files):
                return False, ["Missing required keys ('frames', 'actions')"]

            frames = data["frames"]
            actions = data["actions"]

            if frames.ndim != 4:
                errors.append(f"Expected 4D frames, got {frames.ndim}D")
            else:
                if len(frames) == 0:
                    errors.append("Frames array is empty")
                if expected_frames is not None and len(frames) != expected_frames:
                    errors.append(f"Expected {expected_frames} frames, got {len(frames)}")
                if frames.shape[1:] != FRAME_SHAPE:
                    errors.append(f"Expected frame shape (*, {FRAME_SHAPE}), got {frames.shape}")

            if frames.dtype != FRAME_DTYPE:
                errors.append(f"Expected frame dtype {FRAME_DTYPE}, got {frames.dtype}")

            if actions.ndim != 1:
                errors.append(f"Expected 1D actions, got {actions.ndim}D")
            elif frames.ndim == 4 and len(actions) != len(frames):
                errors.append(f"Action length {len(actions)} != frame count {len(frames)}")

            if actions.dtype != ACTION_DTYPE:
                errors.append(f"Expected action dtype {ACTION_DTYPE}, got {actions.dtype}")

            invalid_ids = set(np.unique(actions).tolist()) - set(VALID_ACTION_IDS)
            if invalid_ids:
                errors.append(f"Invalid action IDs: {sorted(invalid_ids)}")

    except (OSError, ValueError, KeyError) as error:
        errors.append(f"File read error: {error}")

    return len(errors) == 0, errors


def main() -> int:
    episode_files = get_episode_paths(DATASET_DIR)
    print("WorldForge Dataset Validation")
    print("-" * 40)

    if len(episode_files) != EXPECTED_EPISODES:
        print(f"Expected {EXPECTED_EPISODES} episodes, found {len(episode_files)}")
        return 1

    valid_count = 0
    for file_path in episode_files:
        ok, errors = validate_episode(file_path, expected_frames=10)
        if ok:
            print(f"VALID: {file_path.name}")
            valid_count += 1
        else:
            print(f"FAILED: {file_path.name} -> {'; '.join(errors)}")

    print("-" * 40)
    print(f"Total episodes: {len(episode_files)}")
    print(f"Valid episodes: {valid_count}")
    print(f"Invalid episodes: {len(episode_files) - valid_count}")

    if valid_count == EXPECTED_EPISODES:
        print("All WorldForge episodes validated successfully!")
        return 0
    print("Dataset validation completed with errors.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
