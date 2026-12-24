
import numpy as np
from pathlib import Path

# Dataset directory
DATASET_DIR = Path(__file__).parent / "dataset"


def analyze_dataset():

    episode_files = sorted(
        DATASET_DIR.glob("episode_*.npz")
    )

    total_episodes = len(episode_files)
    total_frames = 0
    total_size = 0
    action_distribution = {}

    print("\nWORLD FORGE DATASET STATISTICS")
    print("=" * 40)

    for file_path in episode_files:

        total_size += file_path.stat().st_size

        with np.load(file_path, allow_pickle=False) as data:

            frames = data["frames"]
            actions = data["actions"]

            total_frames += len(frames)

            unique_actions, counts = np.unique(
                actions, return_counts=True
            )

            for action, count in zip(unique_actions, counts):
                action = int(action)
                action_distribution[action] = (
                    action_distribution.get(action, 0) + int(count)
                )

    average_frames = (
        total_frames / total_episodes
        if total_episodes else 0
    )

    print("Total Episodes:", total_episodes)
    print("Total Frames:", total_frames)
    print("Average Frames per Episode:", average_frames)
    print("Dataset Size:", round(total_size / 1024, 2), "KB")

    print("\nAction Distribution:")
    for action, count in sorted(action_distribution.items()):
        print(f"Action {action}: {count} occurrences")

    print("\nDataset analysis completed!")


if __name__ == "__main__":
    analyze_dataset()
