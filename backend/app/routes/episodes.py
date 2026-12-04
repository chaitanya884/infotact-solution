from fastapi import APIRouter
from app.config import DATA_DIR
from app.schemas import EpisodeInfo
from app.services.loader import list_episodes

router = APIRouter(prefix="/episodes", tags=["Episodes"])


@router.get("", response_model=list[EpisodeInfo])
def get_episodes() -> list[EpisodeInfo]:
    return list_episodes(DATA_DIR)
