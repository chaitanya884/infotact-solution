
import numpy as np
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "dataset"

EXPECTED_SHAPE = (64, 64, 3)
VALID_ACTIONS = {0, 1, 2, 3, 4}


def check_episode(file_path):

    issues = []

    try:
        with np.load(file_path, allow_pickle=False) as data:

            if not {"frames", "actions"}.issubset(data.files):
                return ["Missing frames or actions"]

            frames = data["frames"]
            actions = data["actions"]

            if frames.ndim != 4:
                return ["Invalid frame dimensions"]

            if frames.shape[1:] != EXPECTED_SHAPE:
                issues.append("Incorrect image dimensions")

            if frames.dtype != np.uint8:
                issues.append("Incorrect frame data type")

            if len(frames) == 0:
                issues.append("No frames found")

            if not np.isfinite(frames).all():
                issues.append("Non-finite frame values")

            if frames.size > 0:
                if frames.min() < 0 or frames.max() > 255:
                    issues.append("Pixel values outside RGB range")

            if len(actions) != len(frames):
                issues.append("Frame and action counts differ")

            if actions.ndim != 1:
                issues.append("Actions must be one-dimensional")

            if not np.issubdtype(actions.dtype, np.integer):
                issues.append("Actions must contain integers")

            if not set(np.unique(actions)).issubset(VALID_ACTIONS):
                issues.append("Unknown action IDs")

            if len(frames) > 1:
                duplicate_count = sum(
                    np.array_equal(frames[i], frames[i - 1])
                    for i in range(1, len(frames))
                )
                if duplicate_count:
                    issues.append(
                        f"{duplicate_count} consecutive duplicate frames"
                    )

    except (OSError, ValueError, KeyError) as error:
        issues.append(f"File reading error: {error}")

    return issues


def main():

    files = sorted(DATASET_DIR.glob("episode_*.npz"))

    print("WORLD FORGE EPISODE QUALITY REPORT")
    print("=" * 40)

    if not files:
        print("No episode files found.")
        return

    passed = 0

    for file_path in files:

        issues = check_episode(file_path)

        if issues:
            print(f"\nWARNING: {file_path.name}")
            for issue in issues:
                print("-", issue)
        else:
            print(f"\nPASS: {file_path.name}")
            passed += 1

    print("\n" + "=" * 40)
    print("Total episodes:", len(files))
    print("Passed:", passed)
    print("Needs review:", len(files) - passed)


if __name__ == "__main__":
    main()
