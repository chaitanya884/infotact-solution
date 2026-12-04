from pathlib import Path
import numpy as np
from app.schemas import EpisodeInfo


def list_episodes(data_dir: str) -> list[EpisodeInfo]:
    base_path = Path(data_dir)
    if not base_path.exists() or not base_path.is_dir():
        return []

    episodes: list[EpisodeInfo] = []
    for npz_file in sorted(base_path.glob("*.npz")):
        try:
            with np.load(npz_file, allow_pickle=False) as archive:
                keys = list(archive.files)
                latent_shape = None
                actions_shape = None
                num_frames = None

                for candidate_latent in ("latents", "latent", "frames", "video"):
                    if candidate_latent in archive:
                        latent_shape = list(archive[candidate_latent].shape)
                        if latent_shape:
                            num_frames = latent_shape[0]
                        break

                for candidate_actions in ("actions", "action"):
                    if candidate_actions in archive:
                        actions_shape = list(archive[candidate_actions].shape)
                        break

                episodes.append(
                    EpisodeInfo(
                        episode_id=npz_file.stem,
                        file_name=npz_file.name,
                        keys=keys,
                        latent_shape=latent_shape,
                        actions_shape=actions_shape,
                        num_frames=num_frames,
                    )
                )
        except Exception as exc:
            episodes.append(
                EpisodeInfo(
                    episode_id=npz_file.stem,
                    file_name=npz_file.name,
                    keys=[f"error: {exc}"],
                )
            )
    return episodes
