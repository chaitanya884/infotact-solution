from pathlib import Path
from fastapi import APIRouter
from app.config import DATA_DIR
from app.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="worldforge-backend",
        data_dir=DATA_DIR,
        data_dir_exists=Path(DATA_DIR).exists(),
    )
