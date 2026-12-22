"""Branch camera publisher, independent recorder and SOP control bridge."""

import asyncio
from contextlib import ExitStack
from fractions import Fraction
import json
import logging
import os
from pathlib import Path
import random
import signal
import time
from urllib.parse import urlsplit, urlunsplit

from aiortc import MediaStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import candidate_from_sdp
import av
import cv2
import httpx
import psutil
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from services.ownership import CameraOwnership, ExclusiveLock
from .capture import Camera, FrameServer
from .recording import Recorder, write_state
from .registry import identifier

LOGGER = logging.getLogger(__name__)
CLOCK = Fraction(1, 90000)


def load_json(path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def central_socket(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
        raise ValueError("TVS_SERVER_URL must be an HTTP(S) server address or /branch URL")
    if parsed.path.rstrip("/") not in ("", "/branch"):
        raise ValueError("TVS_SERVER_URL must point to the server root or /branch")
    return urlunsplit(("wss" if parsed.scheme == "https" else "ws", parsed.netloc, "/monitoring/agent", "", ""))


class CameraTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, camera, fps, width):
        super().__init__()
        self.camera, self.interval, self.width = camera, 1 / fps, width
        self.previous = 0
        self.last = self.first = None
        self.pts = -1

    async def recv(self):
        if self.last is not None:
            await asyncio.sleep(max(0, self.interval - (time.monotonic() - self.last)))
        while self.readyState == "live" and self.camera.monitoring:
            sample = await asyncio.to_thread(self.camera.next_sample, self.previous)
            if sample:
                break
        else:
            raise MediaStreamError
        self.previous = sample.sequence
        self.last = time.monotonic()
        if self.first is None:
            self.first = sample.stamp
        data = sample.frame
        width = min(self.width, data.shape[1]) // 2 * 2
        height = max(2, round(data.shape[0] * width / data.shape[1]) // 2 * 2)
        if data.shape[:2] != (height, width):
            data = cv2.resize(data, (width, height), interpolation=cv2.INTER_AREA)
        frame = av.VideoFrame.from_ndarray(data, format="bgr24")
        self.pts = max(self.pts + 1, round((sample.stamp - self.first) * 90000))
        frame.pts, frame.time_base = self.pts, CLOCK
        return frame


class Agent:
    def __init__(self):
        self.machine = identifier(os.environ["TVS_MACHINE_ID"])
        self.branch = identifier(os.environ["TVS_BRANCH_ID"])
        self.token = os.environ["TVS_AGENT_TOKEN"]
        if len(self.token) < 32:
            raise ValueError("TVS_AGENT_TOKEN must be the provisioned agent token")
        self.url = central_socket(os.environ["TVS_SERVER_URL"])
        self.directory = Path(os.environ.get("TVS_AGENT_DIR", "runtime/monitoring/branch")).resolve()
        self.settings_file = self.directory / "controls.json"
        self.gate = Path(os.environ.get("EMBSYS_INFERENCE_GATE", str(self.directory / "inference.json")))
        self.sop_socket = Path(os.environ.get("EMBSYS_SHARED_CAMERA_SOCKET", str(self.directory / "camera.sock")))
        self.sop_url = os.environ.get("TVS_SOP_URL", "http://127.0.0.1:8765")
        if self.sop_url:
            local = urlsplit(self.sop_url)
            if local.hostname not in ("127.0.0.1", "::1", "localhost") or local.scheme not in ("http", "https"):
                raise ValueError("TVS_SOP_URL must address the local SOP controller")
        self.sop_token = os.environ.get("EMBSYS_API_TOKEN", "")
        self.config = load_json(Path(os.environ["TVS_CAMERAS_FILE"]), None)
        if not isinstance(self.config, dict) or not 1 <= len(self.config.get("cameras", [])) <= 16:
            raise ValueError("Configure between 1 and 16 cameras")
        self.cameras = {}
        sources = set()
        for config in self.config["cameras"]:
            camera_id = identifier(config["id"])
            source = config["source"]
            if type(source) is not int and (not isinstance(source, str) or
                                            (source != "test" and urlsplit(source).scheme not in ("rtsp", "rtsps"))):
                raise ValueError("Camera source must be a USB index, RTSP URL, or test")
            if camera_id in self.cameras or (source != "test" and source in sources):
                raise ValueError("Each physical camera source and camera ID must be unique")
            sources.add(source)
            camera = Camera(config)
            width, height = map(int, camera.resolution.split("x"))
            if min(width, height) < 2 or width * height * 3 > 100_000_000 or not 1 <= camera.fps <= 120:
                raise ValueError(f"Invalid resolution or FPS for {camera_id}")
            root = Path(os.environ.get("TVS_RECORDING_DIR", str(self.directory / "recordings"))) / camera_id
            camera.recorder = Recorder(root, self.machine, self.branch, camera_id,
                                       max(2, int(os.environ.get("TVS_SEGMENT_SECONDS", 60))),
                                       max(0, int(os.environ.get("TVS_MIN_FREE_MIB", 1024))) * 1048576,
                                       min(64, max(2, int(os.environ.get("TVS_RECORD_QUEUE", 12)))),
                                       appraiser=config.get("appraiser", ""))
            self.cameras[camera_id] = camera
        self.primary = self.cameras[self.config.get("sop_camera", next(iter(self.cameras)))]
        self.stream_fps = min(60, max(1, int(os.environ.get("TVS_STREAM_FPS", 15))))
        self.stream_width = min(1920, max(160, int(os.environ.get("TVS_STREAM_WIDTH", 960))))
        self.ice = RTCConfiguration([RTCIceServer(**item) for item in json.loads(os.environ.get("TVS_AGENT_ICE_SERVERS", "[]"))])
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.peers = {}
        self.controls = {}
        self.inference = False
        self.stop = asyncio.Event()
        self.control_lock = asyncio.Lock()

    def start_local(self):
        self.controls = load_json(self.settings_file, {})
        for camera in self.cameras.values():
            saved = self.controls.get(camera.id, {})
            camera.monitoring = saved.get("monitoring", True) is True
            if saved.get("recording") is True:
                try:
                    camera.recorder.start()
                except (OSError, RuntimeError) as exc:
                    camera.recorder.error = str(exc)
            camera.thread.start()
        if self.sop_url:
            self.inference = load_json(self.gate, {}).get("enabled") is True
            write_state(self.gate, {"enabled": self.inference})

    def stop_local(self):
        for camera in self.cameras.values():
            camera.stopping.set()
        for camera in self.cameras.values():
            camera.stop()
            try:
                camera.recorder.stop(wait=True)
            except RuntimeError as exc:
                LOGGER.error("%s", exc)

    async def state(self, client):
        sop = dict(available=False, enabled=self.inference, state="UNAVAILABLE")
        if not self.sop_url:
            sop["state"] = "DISABLED"
        else:
            try:
                headers = {"Authorization": f"Bearer {self.sop_token}"} if self.sop_token else {}
                response = await client.get(self.sop_url + "/api/hardware", headers=headers)
                response.raise_for_status()
                backend = response.json()
                if "live_inference_enabled" in backend and backend.get("shared_camera"):
                    session = (backend.get("current") or {}).get("session_id")
                    health = backend.get("health", {}).get(session, {})
                    sop.update(available=True, enabled=backend["live_inference_enabled"],
                               state=backend["state"], analysis_fps=health.get("analysis_fps"),
                               cpu=health.get("cpu_percent"), ram_mib=health.get("rss_mb"),
                               active=(backend.get("current") or {}).get("status") in ("STARTING", "RUNNING"))
                else:
                    sop["state"] = "SHARED CAMERA CONFIGURATION REQUIRED"
            except (httpx.HTTPError, KeyError, ValueError):
                pass
        return dict(cameras=[camera.status() for camera in self.cameras.values()], sop=sop,
                    agent=dict(cpu=round(self.process.cpu_percent(), 1),
                               ram_mib=round(self.process.memory_info().rss / 1048576, 1)))

    async def send(self, ws, action, request_id, **data):
        await ws.send(json.dumps(dict(type=action, id=request_id, **data)))

    async def close_peer(self, request_id):
        entry = self.peers.pop(request_id, None)
        if entry:
            pc, track, _ = entry
            track.stop()
            await pc.close()

    async def incoming(self, ws, msg):
        request_id = msg["id"]
        camera = self.cameras.get(msg.get("camera"))
        if not camera or not camera.monitoring or len(self.peers) >= 8:
            await self.send(ws, "left", request_id, message="Live monitoring is unavailable on this camera")
            return
        pc = RTCPeerConnection(self.ice)
        track = CameraTrack(camera, self.stream_fps, self.stream_width)
        self.peers[request_id] = (pc, track, camera.id)

        @pc.on("connectionstatechange")
        async def connection_changed():
            if pc.connectionState == "failed" and request_id in self.peers:
                try:
                    await self.send(ws, "left", request_id, message="Video media connection failed")
                except WebSocketException:
                    pass
                finally:
                    await self.close_peer(request_id)

        try:
            pc.addTransceiver(track, direction="sendonly")
            await pc.setLocalDescription(await pc.createOffer())
            if request_id in self.peers:
                await self.send(ws, "offer", request_id, sdp=pc.localDescription.sdp)
        except (ValueError, RuntimeError):
            await self.close_peer(request_id)
            await self.send(ws, "left", request_id, message="Video negotiation failed")

    async def negotiate(self, ws, msg):
        request_id = msg["id"]
        pc, _, _ = self.peers[request_id]
        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=msg["sdp"], type="answer"))
        except (ValueError, RuntimeError) as exc:
            LOGGER.warning("Video negotiation failed: %s", exc)
            await self.close_peer(request_id)
            await self.send(ws, "left", request_id, message="Video negotiation failed")

    async def control(self, ws, msg, client):
        request_id = msg["id"]
        success, message = True, "Branch confirmed the change"
        async with self.control_lock:
            try:
                feature, value = msg["feature"], msg["value"]
                if feature == "inference":
                    message = await self.set_inference(client, value)
                else:
                    camera = self.cameras[msg["camera"]]
                    await self.camera_control(ws, camera, feature, value)
            except (KeyError, OSError, RuntimeError, ValueError) as exc:
                success, message = False, str(exc)
        await self.send(ws, "result", request_id, ok=success, message=message)
        await ws.send(json.dumps(dict(type="heartbeat", state=await self.state(client))))

    async def set_inference(self, client, value):
        if not (await self.state(client))["sop"]["available"]:
            raise RuntimeError("Local SOP controller with shared-camera configuration is unavailable")
        await asyncio.to_thread(write_state, self.gate, {"enabled": value})
        self.inference = value
        for _ in range(6):
            applied = (await self.state(client))["sop"]
            if applied["available"] and applied["enabled"] == value and (value or not applied["active"]):
                return "SOP enabled for local START" if value else "SOP disabled; active work enters normal finalization"
            await asyncio.sleep(0.2)
        raise RuntimeError("SOP has not confirmed the requested inference state")

    async def local_control(self, reader, writer):
        try:
            async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
                command = json.loads(await asyncio.wait_for(reader.readline(), 3))
                if not isinstance(command, dict):
                    raise ValueError("Invalid local command")
                action = command.get("action")
                if action == "status":
                    result = await self.state(client)
                else:
                    if type(command.get("value")) is not bool:
                        raise ValueError("Invalid local command value")
                    async with self.control_lock:
                        if action == "recording":
                            camera = self.cameras.get(command.get("camera"))
                            if not camera:
                                raise ValueError("Unknown camera")
                            await self.camera_control(None, camera, action, command["value"])
                            result = camera.recorder.status()
                        elif action == "inference":
                            result = await self.set_inference(client, command["value"])
                        else:
                            raise ValueError("Unknown local command")
            response = dict(ok=True, result=result)
        except (ValueError, OSError, RuntimeError, asyncio.TimeoutError) as exc:
            response = dict(ok=False, message=str(exc))
        try:
            writer.write(json.dumps(response).encode() + b"\n")
            await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    async def camera_control(self, ws, camera, feature, value):
        if feature not in ("recording", "monitoring"):
            raise ValueError("Unknown feature")
        controls = self.controls | {camera.id: self.controls.get(camera.id, {}) | {feature: value}}
        started = feature == "recording" and value and not camera.recorder.status()["active"]
        if started:
            await asyncio.to_thread(camera.recorder.start)
        try:
            await asyncio.to_thread(write_state, self.settings_file, controls)
        except OSError:
            if started:
                camera.recorder.stop()
            raise
        self.controls = controls
        if feature == "recording" and not value:
            camera.recorder.stop()
        if feature == "monitoring":
            camera.monitoring = value
            if not value:
                closing = [key for key, (_, _, camera_id) in self.peers.items() if camera_id == camera.id]
                await asyncio.gather(*(self.close_peer(key) for key in closing))
                for key in closing:
                    await self.send(ws, "left", key, message="Live monitoring disabled")

    async def connected(self, ws, client):
        tasks = set()

        def task(coroutine):
            pending = asyncio.create_task(coroutine)
            tasks.add(pending)
            pending.add_done_callback(tasks.discard)
            pending.add_done_callback(self.report_task)

        async def heartbeats():
            while True:
                await ws.send(json.dumps(dict(type="heartbeat", state=await self.state(client))))
                await asyncio.sleep(3)

        timer = asyncio.create_task(heartbeats())
        try:
            async for raw in ws:
                msg = json.loads(raw)
                action, request_id = msg.get("type"), msg.get("id")
                if action == "control":
                    task(self.control(ws, msg, client))
                elif action == "incoming":
                    task(self.incoming(ws, msg))
                elif action == "answer" and request_id in self.peers:
                    task(self.negotiate(ws, msg))
                elif action == "candidate" and request_id in self.peers:
                    raw_candidate = msg.get("candidate")
                    candidate = None
                    if raw_candidate and raw_candidate.get("candidate"):
                        candidate = candidate_from_sdp(raw_candidate["candidate"].removeprefix("candidate:"))
                        candidate.sdpMid = raw_candidate.get("sdpMid")
                        candidate.sdpMLineIndex = raw_candidate.get("sdpMLineIndex")
                    await self.peers[request_id][0].addIceCandidate(candidate)
                elif action == "left":
                    await self.close_peer(request_id)
        finally:
            timer.cancel()
            # A command already being applied stays local when its connection disappears.
            await asyncio.gather(timer, *list(tasks), return_exceptions=True)
            await asyncio.gather(*(self.close_peer(key) for key in list(self.peers)))

    @staticmethod
    def report_task(task):
        if not task.cancelled():
            error = task.exception()
            if error and not isinstance(error, WebSocketException):
                LOGGER.warning("Branch request failed: %s", error)

    async def run(self):
        headers = {"Authorization": f"Bearer {self.token}", "X-Machine-ID": self.machine, "X-Branch-ID": self.branch}
        delay = 1
        async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
            while True:
                try:
                    async with connect(self.url, additional_headers=headers, open_timeout=6,
                                       ping_interval=5, ping_timeout=5, max_size=131072, proxy=None) as ws:
                        LOGGER.info("Connected to central server as %s", self.machine)
                        delay = 1
                        await self.connected(ws, client)
                except (OSError, WebSocketException, asyncio.TimeoutError) as exc:
                    LOGGER.info("Central connection unavailable; retrying: %s", exc)
                await asyncio.sleep(delay + random.uniform(0, 0.4))
                delay = min(20, delay * 2)


async def supervise(agent):
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(name, agent.stop.set)
    with ExitStack() as stack:
        stack.enter_context(ExclusiveLock(agent.directory / "agent.lock"))
        if any(camera.source != "test" for camera in agent.cameras.values()):
            stack.enter_context(CameraOwnership())
        if agent.sop_url:
            frames = FrameServer(agent.sop_socket, agent.primary)
            stack.callback(frames.close)
        stack.callback(agent.stop_local)
        agent.start_local()
        path = agent.directory / "control.sock"
        if path.is_socket():
            path.unlink()
        local_server = await asyncio.start_unix_server(agent.local_control, path=str(path), limit=4096)
        os.chmod(path, 0o600)
        stack.callback(path.unlink, missing_ok=True)
        async with local_server:
            network = asyncio.create_task(agent.run())
            stopping = asyncio.create_task(agent.stop.wait())
            done, _ = await asyncio.wait((network, stopping), return_when=asyncio.FIRST_COMPLETED)
            if network in done:
                stopping.cancel()
                await network
            else:
                network.cancel()
                await asyncio.gather(network, return_exceptions=True)


def main():
    os.umask(0o077)
    logging.basicConfig(level=os.environ.get("TVS_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    cv2.setNumThreads(1)
    asyncio.run(supervise(Agent()))


if __name__ == "__main__":
    main()
