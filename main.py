#!/usr/bin/env python3
"""Single-controller service entry point; desktop clients are separate processes."""

import argparse, importlib.util, os, sys
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if importlib.util.find_spec("fastapi") is None:
    managed = ROOT / "runtime/environments/controller/bin/python"
    if managed.exists():
        os.execv(str(managed), [str(managed), __file__, *sys.argv[1:]])


def supervise_serial_panel(stop, settings, url, config):
    """Restart only the panel; its lifetime does not own any engine."""
    import subprocess

    log = logging.getLogger("uvicorn.error")
    command = [
        sys.executable, "-m", "hardware.physical_panel",
        "--parent-pid", str(os.getpid()), "--url", url,
    ]
    if config:
        command.extend(("--config", str(config)))
    environment = dict(os.environ, EMBSYS_API_TOKEN=settings.token)
    while not stop.is_set():
        try:
            panel = subprocess.Popen(command, cwd=ROOT, env=environment)
        except OSError as exc:
            log.error("Could not start Arduino panel: %s", exc)
        else:
            while panel.poll() is None and not stop.wait(.5):
                pass
            if panel.poll() is None:
                panel.terminate()
                try:
                    panel.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    panel.kill()
                    panel.wait()
            elif not stop.is_set():
                log.warning("Arduino panel exited with code %s; restarting panel only", panel.returncode)
        stop.wait(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("production", "debug"), default="production")
    parser.add_argument("--hardware", choices=("virtual", "serial"), default="virtual")
    parser.add_argument("--serial-config", type=Path, help="Arduino panel device and mappings JSON")
    parser.add_argument("--serial-url", help="Override the Arduino panel's controller URL")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument(
        "--replay-source",
        help="Recorded-video source; requires an isolated --runtime directory",
    )
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    args = parser.parse_args()
    from core.config import Settings, ROOT

    settings = Settings.load(
        mode=args.mode,
        hardware=args.hardware,
        host=args.host,
        port=args.port,
        runtime=args.runtime,
        replay_source=args.replay_source,
    )
    if args.replay_source:
        if not args.runtime or not settings.runtime.is_relative_to(
            (ROOT / "runtime/validation").resolve()
        ):
            parser.error(
                "Replay requires --runtime inside runtime/validation; production records must not be used"
            )
        if not Path(args.replay_source).is_file():
            parser.error("Replay source must be an existing recorded-video file")
        settings.enabled = ("purity", "packet", "releasing")
    if settings.host not in ("127.0.0.1", "localhost", "::1") and not (
        args.tls_cert and args.tls_key
    ):
        parser.error("LAN access requires TLS certificate/key and an API token")
    if args.hardware == "serial":
        from hardware.serial import SerialSettings

        configured = args.serial_config or os.environ.get("EMBSYS_SERIAL_CONFIG")
        if configured:
            args.serial_config = Path(configured).resolve()
        try:
            SerialSettings.load(args.serial_config)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(f"Invalid Arduino panel configuration: {exc}")
    os.umask(0o077)
    settings.runtime.mkdir(parents=True, exist_ok=True)
    from services.ownership import ExclusiveLock
    from core.store import Store
    from core.controller import Controller
    from backend.api import create_app
    import threading
    import uvicorn

    with ExclusiveLock(settings.runtime / "controller.lock"):
        store = Store(settings.runtime / "queue.sqlite3")
        controller = Controller(store, settings)
        panel_stop = threading.Event()
        panel_thread = None
        try:
            if args.hardware == "serial":
                host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(settings.host, settings.host)
                host = f"[{host}]" if ":" in host else host
                scheme = "https" if args.tls_cert and args.tls_key else "http"
                url = args.serial_url or f"{scheme}://{host}:{settings.port}"
                panel_thread = threading.Thread(
                    target=supervise_serial_panel, name="arduino-panel-supervisor",
                    args=(panel_stop, settings, url, args.serial_config), daemon=True,
                )
                panel_thread.start()
            uvicorn.run(
                create_app(controller),
                host=settings.host,
                port=settings.port,
                workers=1,
                ssl_certfile=args.tls_cert,
                ssl_keyfile=args.tls_key,
            )
        finally:
            panel_stop.set()
            if panel_thread is not None:
                panel_thread.join(6)
            store.close()


if __name__ == "__main__":
    main()
