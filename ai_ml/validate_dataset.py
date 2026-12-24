
import numpy as np
from pathlib import Path

# WorldForge dataset directory
DATASET_DIR = Path(__file__).parent / "dataset"

# Expected dataset specifications
EXPECTED_EPISODES = 10
EXPECTED_FRAMES = 10
EXPECTED_HEIGHT = 64
EXPECTED_WIDTH = 64
VALID_ACTIONS = {0, 1, 2, 3, 4}


def validate_episode(file_path):
    """Validate one WorldForge episode."""

    try:
        with np.load(file_path, allow_pickle=False) as data:

            # Check required keys
            required_keys = {"frames", "actions"}

            if not required_keys.issubset(data.files):
                print(f"FAILED: {file_path.name} - Missing keys")
                return False

            frames = data["frames"]
            actions = data["actions"]

            # Check frame shape
            expected_shape = (
                EXPECTED_FRAMES,
                EXPECTED_HEIGHT,
                EXPECTED_WIDTH,
                3
            )

            if frames.shape != expected_shape:
                print(f"FAILED: {file_path.name} - Invalid frame shape")
                return False

            # Check frame data type
            if frames.dtype != np.uint8:
                print(f"FAILED: {file_path.name} - Invalid frame dtype")
                return False

            # Check action shape
            if actions.shape != (EXPECTED_FRAMES,):
                print(f"FAILED: {file_path.name} - Invalid action shape")
                return False

            # Check action data type
            if actions.dtype != np.int64:
                print(f"FAILED: {file_path.name} - Invalid action dtype")
                return False

            # Check action values
            if not set(np.unique(actions)).issubset(VALID_ACTIONS):
                print(f"FAILED: {file_path.name} - Invalid action values")
                return False

            print(f"VALID: {file_path.name}")
            return True

    except (OSError, ValueError, KeyError) as error:
        print(f"FAILED: {file_path.name} - {error}")
        return False


def main():

    episode_files = sorted(
        DATASET_DIR.glob("episode_*.npz")
    )

    print("WorldForge Dataset Validation")
    print("-" * 40)

    if len(episode_files) != EXPECTED_EPISODES:
        print(
            f"Expected {EXPECTED_EPISODES} episodes, "
            f"found {len(episode_files)}"
        )
        return

    valid_count = 0

    for file_path in episode_files:
        if validate_episode(file_path):
            valid_count += 1

    print("-" * 40)
    print(f"Total episodes: {len(episode_files)}")
    print(f"Valid episodes: {valid_count}")
    print(f"Invalid episodes: {len(episode_files) - valid_count}")

    if valid_count == EXPECTED_EPISODES:
        print("All WorldForge episodes validated successfully!")
    else:
        print("Dataset validation completed with errors.")


if __name__ == "__main__":
    main()
