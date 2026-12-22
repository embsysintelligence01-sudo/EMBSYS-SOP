"""One-room, two-peer WebRTC prototype. Run with python server.py."""
import json
import secrets
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

app = FastAPI()
ROOM = secrets.token_urlsafe(12)
peers: list[WebSocket] = []

@app.get("/")
async def home():
    return FileResponse(Path(__file__).with_name("index.html"))

@app.websocket("/signal")
async def signal(ws: WebSocket):
    await ws.accept()
    if ws.query_params.get("code") != ROOM or len(peers) >= 2:
        await ws.send_json({"type": "error", "message": "Wrong room code or room is full."})
        await ws.close()
        return
    peers.append(ws)
    try:
        if len(peers) == 2:
            await peers[0].send_json({"type": "start"})
        while True:
            raw = await ws.receive_text()
            if len(raw) > 128_000:
                await ws.close(code=1009)
                break
            try:
                msg = json.loads(raw)
                if not isinstance(msg, dict) or msg.get("type") not in ("offer", "answer", "candidate"):
                    continue
            except (ValueError, TypeError):
                continue
            for other in list(peers):
                if other is not ws:
                    try:
                        await other.send_json(msg)
                    except (RuntimeError, OSError, WebSocketDisconnect):
                        pass
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass
    finally:
        if ws in peers:
            peers.remove(ws)
        for other in list(peers):
            try:
                await other.send_json({"type": "left"})
            except (RuntimeError, OSError, WebSocketDisconnect):
                pass

if __name__ == "__main__":
    print(f"Room code (share only with your test partner): {ROOM}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8765, ws_max_size=131072)
