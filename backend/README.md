# WorldForge Backend

FastAPI + `aiortc` service streaming `.npz` episode video and handling `"actions"` data-channel messages.

## Run Locally

- Set `WORLDFORGE_DATA_DIR` to `C:\worldforge\infotact-solution\ai_ml\dataset`.
- Start server: `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`

## Endpoints & WebRTC Contract

- `GET /health` — Service health check.
- `GET /episodes` — Lists available `.npz` episodes from `WORLDFORGE_DATA_DIR`.
- `POST /webrtc/offer` — Accepts `{ "sdp": "...", "type": "offer" }` and returns `{ "sdp": "...", "type": "answer", "peer_id": "..." }`.
- Send JSON action payloads over `"actions"`, e.g. `{"type": "action", "action": "step"}`.
