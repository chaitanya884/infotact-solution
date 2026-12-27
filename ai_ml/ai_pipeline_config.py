"""Configuration and metadata schema for AI-generated WorldForge episodes."""

from pathlib import Path
from dataset_config import AI_ML_DIR, DEFAULT_FRAMES_PER_EPISODE, FRAME_SHAPE

AI_STAGING_DIR = AI_ML_DIR / "staging_ai_episodes"
AI_VIDEO_INPUT_DIR = AI_ML_DIR / "raw_ai_videos"

REQUIRED_METADATA_FIELDS = ("episode_id", "source_type", "prompt", "generator", "num_frames")
ALLOWED_SOURCE_TYPES = ("synthetic", "ai_generated")


def validate_ai_metadata(meta: dict) -> list[str]:
    """Validate metadata dictionary for a staged AI-generated episode."""
    errors: list[str] = []
    for field in REQUIRED_METADATA_FIELDS:
        if field not in meta or meta[field] in (None, ""):
            errors.append(f"Missing or empty metadata field: {field}")
    if meta.get("source_type") not in ALLOWED_SOURCE_TYPES:
        errors.append(f"source_type must be one of {ALLOWED_SOURCE_TYPES}")
    num_frames = meta.get("num_frames")
    if not isinstance(num_frames, int) or num_frames <= 0:
        errors.append("num_frames must be a positive integer")
    return errors


def list_staged_episodes(staging_dir: Path = AI_STAGING_DIR) -> list[Path]:
    """List staged AI-generated NPZ files without creating dummy files."""
    staging_path = Path(staging_dir)
    if not staging_path.exists():
        return []
    return sorted(staging_path.glob("episode_*.npz"))


def get_pipeline_spec() -> dict:
    """Return the target specification for AI-generated WorldForge episodes."""
    return {
        "frame_shape": FRAME_SHAPE,
        "default_frames": DEFAULT_FRAMES_PER_EPISODE,
        "staging_dir": str(AI_STAGING_DIR),
        "video_input_dir": str(AI_VIDEO_INPUT_DIR),
    }
