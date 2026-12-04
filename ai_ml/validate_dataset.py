
import numpy as np
from pathlib import Path

dataset_dir = Path(__file__).parent / "dataset"
episode_files = sorted(dataset_dir.glob("episode_*.npz"))

print("Total episode files:", len(episode_files))

for file_path in episode_files:
    with np.load(file_path, allow_pickle=False) as data:
        frames = data["frames"]
        actions = data["actions"]

        assert frames.shape == (10, 64, 64, 3)
        assert frames.dtype == np.uint8
        assert actions.shape == (10,)
        assert actions.dtype == np.int64
        assert np.all((actions >= 0) & (actions <= 4))

    print("Valid:", file_path.name)

assert len(episode_files) == 10

print("\nAll 10 episodes validated successfully!")
