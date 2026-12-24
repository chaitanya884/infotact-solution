
import os
import numpy as np

DATASET_DIR = "ai_ml/dataset"

episode_files = sorted(
    file for file in os.listdir(DATASET_DIR)
    if file.endswith(".npz")
)

if not episode_files:
    print("No NPZ episodes found.")
    raise SystemExit(1)

valid_count = 0
failed_count = 0

print("WORLD FORGE DATASET INTEGRITY CHECK")
print("-----------------------------------")

for file in episode_files:
    path = os.path.join(DATASET_DIR, file)

    try:
        with np.load(path, allow_pickle=False) as data:
            if "frames" not in data or "actions" not in data:
                raise ValueError("Missing frames or actions key.")

            frames = data["frames"]
            actions = data["actions"]

            if frames.ndim != 4:
                raise ValueError("Frames must have 4 dimensions.")

            if frames.shape[1:] != (64, 64, 3):
                raise ValueError("Incorrect frame dimensions.")

            if frames.dtype != np.uint8:
                raise ValueError("Frames must use uint8.")

            if actions.ndim != 1:
                raise ValueError("Actions must be one-dimensional.")

            if not np.issubdtype(actions.dtype, np.integer):
                raise ValueError("Actions must contain integers.")

            if len(frames) != len(actions):
                raise ValueError("Frame and action counts do not match.")

            if len(frames) == 0:
                raise ValueError("Episode is empty.")

            if not np.isin(actions, [0, 1, 2, 3, 4]).all():
                raise ValueError("Unknown action ID found.")

        print(file, "- VALID")
        valid_count += 1

    except (OSError, ValueError, KeyError) as error:
        print(file, "- INVALID:", error)
        failed_count += 1

print("\nSUMMARY")
print("Total episodes:", len(episode_files))
print("Valid episodes:", valid_count)
print("Invalid episodes:", failed_count)
