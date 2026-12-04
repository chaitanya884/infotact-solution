from enum import IntEnum
from typing import Optional
from pydantic import BaseModel, Field


class ActionCode(IntEnum):
    TURN_LEFT = 0
    TURN_RIGHT = 1
    MOVE_FORWARD = 2


class HealthResponse(BaseModel):
    status: str
    service: str
    data_dir: str
    data_dir_exists: bool


class EpisodeInfo(BaseModel):
    episode_id: str
    file_name: str
    keys: list[str]
    latent_shape: Optional[list[int]] = None
    actions_shape: Optional[list[int]] = None
    num_frames: Optional[int] = None


class SessionStartRequest(BaseModel):
    episode_id: Optional[str] = Field(default=None, description="Optional starting episode ID")
    context_length: int = Field(default=4, ge=1, le=16)


class SessionStartResponse(BaseModel):
    session_id: str
    status: str
    context_length: int
    available_actions: dict[str, int]


class ActionRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    action: ActionCode


class ActionResponse(BaseModel):
    session_id: str
    step: int
    action: int
    action_name: str
    status: str
    message: str
