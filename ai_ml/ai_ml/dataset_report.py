
import os
import numpy as np

DATASET_DIR = "ai_ml/dataset"

episode_files = sorted(
    file for file in os.listdir(DATASET_DIR)
    if file.endswith(".npz")
)

total_frames = 0
total_size = 0
action_counts = {}

print("WORLD FORGE DATASET REPORT")
print("--------------------------")

for file in episode_files:
    path = os.path.join(DATASET_DIR, file)

    with np.load(path) as data:
        frames = data["frames"]
        actions = data["actions"]

        total_frames += len(frames)
        total_size += os.path.getsize(path)

        print(f"\nEpisode: {file}")
        print(f"Frames shape: {frames.shape}")
        print(f"Frame data type: {frames.dtype}")
        print(f"Actions shape: {actions.shape}")

        for action in actions:
            action = int(action)
            action_counts[action] = action_counts.get(action, 0) + 1

print("\nDATASET SUMMARY")
print("--------------------------")
print("Total episodes:", len(episode_files))
print("Total frames:", total_frames)
print("Total size (KB):", round(total_size / 1024, 2))

print("\nAction distribution:")
for action, count in sorted(action_counts.items()):
    print(f"Action {action}: {count}")
