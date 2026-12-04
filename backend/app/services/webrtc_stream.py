import json
from uuid import uuid4

import numpy as np
from av import VideoFrame
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

PEER_CONNECTIONS: dict[str, RTCPeerConnection] = {}

KEY_ACTION_MAP: dict[str, str] = {
    "w": "MOVE_FORWARD",
    "a": "TURN_LEFT",
    "d": "TURN_RIGHT",
    "s": "MOVE_BACKWARD",
    "e": "PICK_OBJECT",
}


class WorldModelVideoTrack(VideoStreamTrack):
    """Streams a synthetic video loop that reacts to incoming WebRTC DataChannel actions."""

    kind = "video"

    def __init__(self, fps: int = 30, width: int = 320, height: int = 240):
        super().__init__()
        self.fps = fps
        self.width = width
        self.height = height
        self.frame_count = 0
        self.last_action = "IDLE"
        self.x_pos = width // 2
        self.hue_shift = 0

    def apply_action(self, raw_msg: str) -> str:
        cleaned = raw_msg.strip()
        if cleaned.startswith("{"):
            payload = json.loads(cleaned)
            cmd = str(payload.get("action") or payload.get("key") or "").strip()
        else:
            cmd = cleaned

        action = KEY_ACTION_MAP.get(cmd.lower(), cmd.upper())
        self.last_action = action

        if action == "TURN_LEFT":
            self.x_pos = max(20, self.x_pos - 15)
        elif action == "TURN_RIGHT":
            self.x_pos = min(self.width - 20, self.x_pos + 15)
        elif action == "MOVE_FORWARD":
            self.hue_shift = (self.hue_shift + 35) % 255
        elif action == "PICK_OBJECT":
            self.hue_shift = (self.hue_shift + 100) % 255

        return action

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()

        frame_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        t = self.frame_count
        frame_rgb[:, :, 0] = (t * 2 + self.hue_shift) % 255
        frame_rgb[:, :, 1] = (np.arange(self.height)[:, None] * 255) // self.height
        frame_rgb[:, :, 2] = (t * 3) % 255

        y0, y1 = self.height // 2 - 12, self.height // 2 + 12
        x0, x1 = max(0, self.x_pos - 12), min(self.width, self.x_pos + 12)
        frame_rgb[y0:y1, x0:x1] = [255, 255, 255]

        video_frame = VideoFrame.from_ndarray(frame_rgb, format="rgb24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        self.frame_count += 1
        return video_frame


async def accept_webrtc_offer(sdp: str, sdp_type: str) -> tuple[str, RTCSessionDescription]:
    peer_id = str(uuid4())
    pc = RTCPeerConnection()
    PEER_CONNECTIONS[peer_id] = pc

    track = WorldModelVideoTrack()
    pc.addTrack(track)

    @pc.on("datachannel")
    def on_datachannel(channel):
        @channel.on("message")
        def on_message(message):
            try:
                applied = track.apply_action(str(message))
                if channel.readyState == "open":
                    channel.send(json.dumps({
                        "status": "ok",
                        "action": applied,
                        "frame": track.frame_count,
                    }))
            except Exception as exc:
                if channel.readyState == "open":
                    channel.send(json.dumps({"status": "error", "detail": str(exc)}))

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            PEER_CONNECTIONS.pop(peer_id, None)

    offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return peer_id, pc.localDescription
