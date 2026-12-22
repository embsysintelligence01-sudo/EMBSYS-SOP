from dataclasses import dataclass
import os
from pathlib import Path
from app.config import tomllib

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    runtime: Path = ROOT / "runtime/production"
    mode: str = "production"
    hardware: str = "virtual"
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = ""
    cpu_threads: int = 2
    max_hosts: int = 2
    max_background: int = 2
    model_cache_seconds: int = 90
    enabled: tuple = ()
    replay_source: str = ""
    initialization_timeout: float = 45.0
    readiness_frame_max_age: float = 2.5
    preload_next: bool = True
    inference_gate: str = ""
    shared_camera_socket: str = ""

    def inference_enabled(self):
        if not self.inference_gate:
            return True
        import json

        try:
            value = json.loads(Path(self.inference_gate).read_text())
            return isinstance(value, dict) and value.get("enabled") is True
        except (OSError, ValueError):
            return False

    @classmethod
    def load(cls, **overrides):
        path = ROOT / "configs/production.toml"
        values = tomllib.loads(path.read_text()) if path.exists() else {}
        values.update({k: v for k, v in overrides.items() if v is not None})
        values["token"] = os.environ.get("EMBSYS_API_TOKEN", values.get("token", ""))
        values["inference_gate"] = os.environ.get("EMBSYS_INFERENCE_GATE", "")
        values["shared_camera_socket"] = os.environ.get("EMBSYS_SHARED_CAMERA_SOCKET", "")
        result = cls(**values)
        result.runtime = Path(result.runtime).resolve()
        if result.shared_camera_socket and result.replay_source:
            raise ValueError("Unset EMBSYS_SHARED_CAMERA_SOCKET when using a recorded replay")
        if bool(result.inference_gate) != bool(result.shared_camera_socket):
            raise ValueError("Set both EMBSYS_INFERENCE_GATE and EMBSYS_SHARED_CAMERA_SOCKET for branch monitoring")
        if (
            result.host not in ("127.0.0.1", "localhost", "::1")
            and len(result.token) < 32
        ):
            raise ValueError(
                "LAN access requires EMBSYS_API_TOKEN with at least 32 characters"
            )
        if result.cpu_threads < 1 or result.max_hosts < 1 or result.max_background < 1:
            raise ValueError("Resource budgets must be positive")
        if result.initialization_timeout <= 0 or result.readiness_frame_max_age <= 0:
            raise ValueError(
                "Initialization timeout and readiness freshness must be positive"
            )
        return result
