from pathlib import Path
import numpy as np


def create_sample_npz(output_path: str = "./data/episodes/episode_001.npz", num_frames: int = 12) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Example latent shape: (T, 4, 8, 8) and actions shape: (T - 1,)
    latents = np.random.randn(num_frames, 4, 8, 8).astype(np.float32)
    actions = np.random.randint(0, 3, size=(num_frames - 1,), dtype=np.int64)

    np.savez(path, latents=latents, actions=actions)
    return path


if __name__ == "__main__":
    created = create_sample_npz()
    print(f"Created sample episode at: {created.resolve()}")
