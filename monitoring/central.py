"""Central FastAPI server. Only signaling and device control pass through it."""

import asyncio
from dataclasses import dataclass, field
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .registry import Registry, SESSION_SECONDS, identifier

WEB = Path(__file__).with_name("web")
FEATURES = ("monitoring", "recording", "inference")
SIGNALS = {"offer", "answer", "candidate"}
COOKIE = "tvs_session"
HEARTBEAT_TIMEOUT = 13
COMMAND_TIMEOUT = 12


@dataclass(eq=False)
class Connection:
    socket: WebSocket
    machine: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    seen: float = field(default_factory=time.monotonic)

    async def send(self, message):
        async with self.lock:
            try:
                await asyncio.wait_for(self.socket.send_json(message), 2)
                return True
            except (RuntimeError, OSError, WebSocketDisconnect, asyncio.TimeoutError):
                return False


@dataclass
class Link:
    hq: Connection
    target: Connection
    machine: str
    kind: str
    accepted: bool


class Rejected(Exception):
    pass


def checked_id(value):
    try:
        return identifier(value)
    except ValueError as exc:
        raise Rejected(str(exc)) from exc


class Hub:
    def __init__(self, registry):
        self.registry = registry
        self.agents = {}
        self.browsers = set()
        self.links = {}
        self.commands = {}

    def agent(self, machine):
        agent = self.agents.get(machine)
        if agent and time.monotonic() - agent.seen < HEARTBEAT_TIMEOUT and self.registry.enabled(machine):
            return agent
        return None

    async def end(self, link_id, reason="Session ended"):
        link = self.links.pop(link_id, None)
        if link:
            message = dict(type="left", id=link_id, message=reason)
            await asyncio.gather(link.hq.send(message), link.target.send(message))

    async def remove(self, peer):
        if self.agents.get(peer.machine) is peer:
            self.agents.pop(peer.machine)
        self.browsers.discard(peer)
        for link_id, link in list(self.links.items()):
            if peer in (link.hq, link.target):
                await self.end(link_id, "Peer disconnected")
        for command_id, (hq, agent, _, _, _) in list(self.commands.items()):
            if peer is agent:
                self.commands.pop(command_id, None)
                await hq.send(dict(type="result", id=command_id, ok=False, message="Branch disconnected. Check its reported state after reconnect."))
            elif peer is hq:
                self.commands.pop(command_id, None)

    async def expire_commands(self):
        for command_id, (hq, _, _, _, sent) in list(self.commands.items()):
            if time.monotonic() - sent >= COMMAND_TIMEOUT and self.commands.pop(command_id, None):
                await hq.send(dict(type="result", id=command_id, ok=False, message="Branch confirmation timed out. Check its reported state."))

    async def browser(self, peer, role, msg):
        action = msg.get("type")
        if action == "ping":
            await peer.send(dict(type="pong"))
            return
        request_id = checked_id(msg.get("id"))
        if action == "control" and role == "hq":
            machine = checked_id(msg.get("machine"))
            agent = self.agent(machine)
            feature, value = msg.get("feature"), msg.get("value")
            if feature not in FEATURES or type(value) is not bool:
                raise Rejected("Invalid control request")
            if not agent:
                raise Rejected("Branch is offline")
            camera = checked_id(msg.get("camera")) if feature != "inference" else None
            await self.expire_commands()
            if request_id in self.commands or any(
                current is agent and current_feature == feature and current_camera == camera
                for _, current, current_feature, current_camera, _ in self.commands.values()
            ):
                raise Rejected("A change is already pending")
            self.commands[request_id] = (peer, agent, feature, camera, time.monotonic())
            if not await agent.send(dict(type="control", id=request_id, feature=feature, value=value, camera=camera)):
                self.commands.pop(request_id, None)
                raise Rejected("Branch is offline")
            return
        if action == "open" and role == "hq":
            machine = checked_id(msg.get("machine"))
            agent = self.agent(machine)
            if not agent:
                raise Rejected("Branch is offline")
            kind = msg.get("kind")
            if request_id in self.links or kind not in ("video", "audio"):
                raise Rejected("Invalid viewing or call request")
            if sum(link.hq is peer and link.kind == kind for link in self.links.values()) >= (4 if kind == "video" else 1):
                raise Rejected("Session limit reached")
            if kind == "audio":
                busy = any(link.machine == machine and link.kind == "audio" for link in self.links.values())
                target = next((browser for browser in self.browsers if browser.machine == machine), None)
                if busy or not target:
                    raise Rejected("Branch operator is unavailable")
            else:
                target = agent
                if sum(link.target is target for link in self.links.values()) >= 8:
                    raise Rejected("Branch viewing capacity reached")
            camera = checked_id(msg.get("camera")) if kind == "video" else None
            self.links[request_id] = Link(peer, target, machine, kind, kind == "video")
            if not await target.send(dict(type="incoming", id=request_id, kind=kind, camera=camera)):
                await self.end(request_id, "Peer unavailable")
            return
        await self.relay(peer, msg, request_id)

    async def relay(self, peer, msg, request_id):
        link = self.links.get(request_id)
        if not link or peer not in (link.hq, link.target):
            return
        action = msg.get("type")
        other = link.target if peer is link.hq else link.hq
        if action == "left":
            await self.end(request_id, str(msg.get("message") or "Session ended")[:160])
        elif action == "ready" and peer is link.target:
            link.accepted = True
            if not await other.send(dict(type="ready", id=request_id)):
                await self.end(request_id)
        elif action in SIGNALS and link.accepted:
            field = "candidate" if action == "candidate" else "sdp"
            value = msg.get(field)
            if (field == "sdp" and not isinstance(value, str)) or (field == "candidate" and not isinstance(value, (dict, type(None)))):
                raise Rejected("Invalid WebRTC signaling message")
            if not await other.send({"type": action, "id": request_id, field: value}):
                await self.end(request_id)

    async def branch_agent(self, peer, msg):
        action = msg.get("type")
        if action == "heartbeat":
            state = msg.get("state")
            if not isinstance(state, dict):
                raise Rejected("Invalid heartbeat")
            peer.seen = time.monotonic()
            self.registry.heartbeat(peer.machine, time.time(), json.dumps(state))
            await self.expire_commands()
            return
        request_id = checked_id(msg.get("id"))
        if action == "result":
            pending = self.commands.get(request_id)
            if pending and pending[1] is peer:
                self.commands.pop(request_id)
                await pending[0].send(dict(type="result", id=request_id, ok=msg.get("ok") is True,
                                           message=str(msg.get("message", ""))[:240]))
        else:
            await self.relay(peer, msg, request_id)


def create_app(registry=None, hq_key=None):
    registry = registry or Registry()
    hq_key = os.environ.get("TVS_HQ_KEY", "") if hq_key is None else hq_key
    if len(hq_key) < 32:
        raise ValueError("TVS_HQ_KEY must be at least 32 characters")
    origins = {origin.strip().rstrip("/") for origin in os.environ.get("TVS_PUBLIC_ORIGINS", "").split(",") if origin.strip()}
    ice = json.loads(os.environ.get("TVS_BROWSER_ICE_SERVERS", "[]"))
    hub = Hub(registry)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/monitoring-assets", StaticFiles(directory=WEB), name="monitoring-assets")

    def origin_allowed(connection):
        origin = connection.headers.get("origin")
        if not origin:
            return False
        if origins:
            return origin in origins
        scheme = "https" if connection.url.scheme in ("https", "wss") else "http"
        return origin == f"{scheme}://{connection.url.netloc}"

    def principal(request):
        account = registry.principal(request.cookies.get(COOKIE, ""))
        if not account:
            raise HTTPException(401, "Sign in required")
        return account

    @app.middleware("http")
    async def security(request, call_next):
        if request.method == "POST" and not origin_allowed(request):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Invalid origin"}, status_code=403)
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        })
        return response

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/hq")

    @app.get("/hq")
    @app.get("/branch")
    def interface():
        return FileResponse(WEB / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/monitoring/login")
    async def login(request: Request):
        from fastapi.responses import JSONResponse

        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise HTTPException(415, "JSON required")
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(400, "Invalid sign-in request") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "Invalid sign-in request")
        role, key = body.get("role"), body.get("key")
        machine = None
        if not isinstance(key, str) or not 32 <= len(key) <= 256:
            raise HTTPException(401, "Invalid access key")
        if role == "branch":
            machine = registry.branch_login(key)
        valid = (role == "hq" and hmac.compare_digest(key.encode(), hq_key.encode())) or bool(machine)
        if not valid:
            raise HTTPException(401, "Invalid access key")
        registry.logout(request.cookies.get(COOKIE, ""))
        response = JSONResponse(dict(role=role, machine=machine))
        response.set_cookie(COOKIE, registry.session(role, machine), max_age=SESSION_SECONDS,
                            httponly=True, secure=request.headers["origin"].startswith("https://"), samesite="strict")
        return response

    @app.post("/monitoring/logout")
    async def logout(request: Request):
        from fastapi.responses import JSONResponse

        token = request.cookies.get(COOKIE, "")
        registry.logout(token)
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE)
        return response

    @app.get("/monitoring/state")
    def state(request: Request):
        account = principal(request)
        devices = []
        for row in registry.devices(account["machine"]):
            device = dict(row)
            device["online"] = hub.agent(device["machine"]) is not None
            device["state"] = json.loads(device["state"]) if device["state"] else {}
            devices.append(device)
        return dict(role=account["role"], devices=devices, ice=ice)

    @app.post("/monitoring/devices/{machine}")
    async def manage_device(machine: str, request: Request):
        if principal(request)["role"] != "hq":
            raise HTTPException(403, "HQ permission required")
        try:
            identifier(machine)
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Invalid device settings")
            if set(body) == {"label"} and isinstance(body["label"], str) and 1 <= len(body["label"].strip()) <= 100:
                registry.rename(machine, body["label"].strip())
            elif set(body) == {"enabled"} and type(body["enabled"]) is bool:
                registry.set_enabled(machine, body["enabled"])
                agent = hub.agents.get(machine)
                if not body["enabled"] and agent:
                    await hub.remove(agent)
                    try:
                        await agent.socket.close(code=4403)
                    except (RuntimeError, WebSocketDisconnect):
                        pass
            else:
                raise ValueError("Enter a valid device label or enabled state")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True}

    async def receive(peer):
        try:
            msg = await asyncio.wait_for(peer.socket.receive_json(), HEARTBEAT_TIMEOUT)
        except (ValueError, KeyError) as exc:
            raise Rejected("Invalid message") from exc
        if not isinstance(msg, dict):
            raise Rejected("Invalid message")
        return msg

    @app.websocket("/monitoring/connect")
    async def browser_socket(ws: WebSocket):
        token = ws.cookies.get(COOKIE, "")
        account = registry.principal(token)
        if not account or not origin_allowed(ws):
            await ws.close(code=4403)
            return
        await ws.accept()
        peer = Connection(ws, account["machine"])
        hub.browsers.add(peer)
        try:
            while registry.principal(token):
                try:
                    msg = await receive(peer)
                except asyncio.TimeoutError:
                    continue  # Transport ping/pong also works while the browser tab is idle.
                if not registry.principal(token):
                    break
                try:
                    await hub.browser(peer, account["role"], msg)
                except Rejected as exc:
                    await peer.send(dict(type="error", id=msg.get("id"), message=str(exc)))
        except (Rejected, asyncio.TimeoutError, WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await hub.remove(peer)
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass

    @app.websocket("/monitoring/agent")
    async def agent_socket(ws: WebSocket):
        auth = ws.headers.get("authorization", "")
        machine = ws.headers.get("x-machine-id", "")
        branch = ws.headers.get("x-branch-id", "")
        if not auth.startswith("Bearer ") or not registry.device(machine, branch, auth[7:]):
            await ws.close(code=4403)
            return
        if hub.agent(machine):
            await ws.close(code=4409)
            return
        await ws.accept()
        peer = Connection(ws, machine)
        hub.agents[machine] = peer
        try:
            await peer.send(dict(type="registered"))
            while hub.agents.get(machine) is peer and registry.enabled(machine):
                await hub.branch_agent(peer, await receive(peer))
        except (Rejected, asyncio.TimeoutError, WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await hub.remove(peer)
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass

    return app


def main():
    import uvicorn

    os.umask(0o077)
    public = urlsplit(os.environ.get("TVS_SERVER_URL", "http://localhost:8780"))
    host = os.environ.get("TVS_BIND_HOST", "127.0.0.1")
    port = int(os.environ.get("TVS_BIND_PORT", "8780"))
    if public.hostname:
        os.environ.setdefault("TVS_PUBLIC_ORIGINS", f"{public.scheme}://{public.netloc}")
    uvicorn.run(create_app(), host=host, port=port, workers=1, ws_max_size=131072,
                ssl_certfile=os.environ.get("TVS_TLS_CERT"), ssl_keyfile=os.environ.get("TVS_TLS_KEY"))


if __name__ == "__main__":
    main()
