import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import ALLOWED_ORIGINS
from app.routes import episodes, health, webrtc
from app.services.webrtc_stream import PEER_CONNECTIONS


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    peers = list(PEER_CONNECTIONS.values())
    if peers:
        await asyncio.gather(*(pc.close() for pc in peers), return_exceptions=True)
    PEER_CONNECTIONS.clear()


app = FastAPI(
    title="WorldForge Backend API",
    description="Action-Conditioned Generative World Model Simulator backend.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(episodes.router)
app.include_router(webrtc.router)
