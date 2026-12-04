from fastapi import APIRouter
from pydantic import BaseModel
from app.services.webrtc_stream import accept_webrtc_offer

router = APIRouter(prefix="/webrtc", tags=["WebRTC"])


class OfferRequest(BaseModel):
    sdp: str
    type: str


class AnswerResponse(BaseModel):
    sdp: str
    type: str
    peer_id: str


@router.post("/offer", response_model=AnswerResponse)
async def create_offer(payload: OfferRequest) -> AnswerResponse:
    peer_id, answer = await accept_webrtc_offer(payload.sdp, payload.type)
    return AnswerResponse(
        sdp=answer.sdp,
        type=answer.type,
        peer_id=peer_id,
    )
