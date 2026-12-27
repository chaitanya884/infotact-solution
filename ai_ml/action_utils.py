"""Action encoding, decoding, and validation utilities for WorldForge."""

import numpy as np
from dataset_config import ACTION_DTYPE, VALID_ACTION_IDS

# Provisional labels matching ai_ml/dataset/action_mapping.md (pending backend confirmation)
ACTION_LABELS: dict[int, str] = {
    0: "provisional_action_0",
    1: "provisional_action_1",
    2: "provisional_action_2",
    3: "provisional_action_3",
    4: "provisional_action_4",
}


def validate_actions(actions: np.ndarray) -> np.ndarray:
    """Verify actions is a 1D int64 array with valid action IDs."""
    arr = np.asarray(actions)
    if arr.ndim != 1:
        raise ValueError(f"actions must be 1D, got {arr.ndim}D")
    if arr.dtype != ACTION_DTYPE:
        raise TypeError(f"actions dtype must be {ACTION_DTYPE}, got {arr.dtype}")
    invalid = set(np.unique(arr).tolist()) - set(VALID_ACTION_IDS)
    if invalid:
        raise ValueError(f"Invalid action IDs found: {sorted(invalid)}")
    return arr


def one_hot_encode_actions(actions: np.ndarray, num_actions: int = len(VALID_ACTION_IDS)) -> np.ndarray:
    """Convert validated 1D int64 action IDs into (T, num_actions) float32 one-hot vectors."""
    validated = validate_actions(actions)
    one_hot = np.zeros((len(validated), num_actions), dtype=np.float32)
    one_hot[np.arange(len(validated)), validated] = 1.0
    return one_hot


def decode_action_ids(actions: np.ndarray) -> list[str]:
    """Map validated action IDs to provisional string labels."""
    validated = validate_actions(actions)
    return [ACTION_LABELS[int(a)] for a in validated]
