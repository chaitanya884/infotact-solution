
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset folder
DATASET_DIR = Path(__file__).parent / "dataset"

# Select episode
EPISODE_FILE = DATASET_DIR / "episode_001.npz"


def visualize_episode():

    if not EPISODE_FILE.exists():
        print("Episode file not found:", EPISODE_FILE)
        return

    with np.load(EPISODE_FILE, allow_pickle=False) as data:

        frames = data["frames"]
        actions = data["actions"]

    print("Episode:", EPISODE_FILE.name)
    print("Frame shape:", frames.shape)
    print("Number of frames:", len(frames))

    # Display selected frames
    selected_indices = np.linspace(
        0, len(frames) - 1,
        min(5, len(frames)),
        dtype=int
    )

    fig, axes = plt.subplots(
        1, len(selected_indices),
        figsize=(15, 4)
    )

    if len(selected_indices) == 1:
        axes = [axes]

    for ax, index in zip(axes, selected_indices):

        ax.imshow(frames[index])
        ax.set_title(
            f"Frame {index}\nAction: {actions[index]}"
        )
        ax.axis("off")

    plt.suptitle("WorldForge Virtual World - Episode 001")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_episode()
