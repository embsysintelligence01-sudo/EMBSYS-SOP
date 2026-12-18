#!/usr/bin/env python3
"""Positive-bed readiness and queued preparation using real workers and isolated records."""

import argparse, json, os, subprocess, sys, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.config import Settings
from core.store import Store
from core.controller import Controller
from app.config import interpreter
from services.ownership import CameraOwnership


def wait(controller, predicate, seconds=90):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if controller.fault:
            raise RuntimeError(controller.fault)
        if predicate():
            return
        time.sleep(0.1)
    raise TimeoutError(str(controller.state()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["linked", "releasing"], default="linked")
    parser.add_argument("--degraded", action="store_true")
    parser.add_argument("--early-start", action="store_true")
    parser.add_argument("--cancel-warmup", action="store_true")
    args = parser.parse_args()
    root = ROOT / "runtime/validation" / ("readiness-" + uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    fixture = ROOT / "runtime/regression-assets/captures/20261026_105116_capture.jpg"
    if args.engine == "releasing" or args.degraded:
        fixture = ROOT / "engines/PacketReleasing/packet_cut_outputs/baseline_frame.jpg"
    video = root / "input.avi"
    subprocess.run(
        [
            str(interpreter("purity")),
            "-c",
            "import cv2,sys;f=cv2.imread(sys.argv[1]);f=cv2.resize(f,(2560,1440) if sys.argv[3]=='linked' else (640,480));w=cv2.VideoWriter(sys.argv[2],cv2.VideoWriter_fourcc(*'MJPG'),10,(f.shape[1],f.shape[0]));assert w.isOpened();[w.write(f) for _ in range(int(sys.argv[4]))];w.release()",
            str(fixture),
            str(video),
            args.engine,
            "1" if args.cancel_warmup else "1000",
        ],
        check=True,
    )
    settings = Settings(
        runtime=root,
        enabled=("purity", "packet", "releasing"),
        replay_source=str(video),
        initialization_timeout=3.0 if args.degraded else 45.0,
    )
    store = Store(root / "queue.sqlite3")
    controller = Controller(store, settings)
    controller.run()
    steps = []
    try:
        session = controller.enqueue(
            "READINESS-DEMO",
            (
                ["purity"]
                if args.cancel_warmup
                else ["purity", "packet"] if args.engine == "linked" else ["releasing"]
            ),
        )
        wait(
            controller,
            lambda: session["session_id"] in controller.preparation
            and controller.preparation[session["session_id"]].get("status")
            in (
                ("LOADING",)
                if args.early_start or args.cancel_warmup
                else ("WARM", "FAILED")
            ),
            120,
        )
        assert not store.rows("SELECT * FROM attempts")
        assert not (
            root / "sessions"
        ).exists(), "Preload attributed evidence before START"
        lease = CameraOwnership()
        lease.acquire()
        lease.release()
        warm = controller.preparation[session["session_id"]]
        assert warm["status"] == (
            "LOADING" if args.early_start or args.cancel_warmup else "WARM"
        ), warm
        queued = controller.state()
        assert not queued["leds"]["ready"] and queued["controls"]["start"]
        if args.engine == "linked":
            assert queued["instruction"] == "PLACE JEWELS ON BED — PRESS START"
        if args.cancel_warmup:
            host = controller.hosts[session["session_id"]]
            controller.command("cancel-start", "START")
            attempt = controller.active["attempt_id"]
            controller.command("cancel-stop", "STOP")
            wait(controller, lambda: controller.active is None)
            wait(controller, lambda: host.process.poll() is not None, 60)
            lease = CameraOwnership()
            lease.acquire()
            lease.release()
            row = store.rows("SELECT * FROM attempts WHERE id=?", (attempt,))[0]
            directory = Path(row["manifest"]).parent
            assert (directory / "engine_result.json").is_file()
            assert not any(
                p.suffix.lower() in (".avi", ".mp4", ".jpg", ".png")
                for p in directory.rglob("*")
            )
            assert row["evidence_status"] == "INCOMPLETE"
            result = dict(
                result="PASSED",
                cancelled_during_warmup=True,
                camera_owned=False,
                media_recorded=False,
                previous_attempt_preserved=True,
                runtime=str(root),
            )
            (ROOT / "outputs/readiness-cancel.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(json.dumps(result, indent=2))
            return
        ids = None
        for index in range(2 if args.engine == "linked" else 1):
            started = time.monotonic()
            controller.command("readiness-start-" + str(index), "START")
            assert not controller.state()["leds"]["ready"]
            expected = "DEGRADED" if args.degraded else "READY"
            wait(
                controller,
                lambda: (controller.active or {}).get("readiness", {}).get("status")
                == expected,
                90,
            )
            current = dict(controller.active)
            state = controller.state()
            assert state["leds"]["ready"] == (expected == "READY")
            if not args.degraded:
                assert state["instruction"] == "READY - PROCEED"
            identity = Path(current["directory"]) / "identity.json"
            if identity.exists():
                captured = (
                    json.loads(identity.read_text())
                    .get("identity", {})
                    .get("tracks", [])
                )
                if captured:
                    ids = [x["id"] for x in captured]
            steps.append(
                dict(
                    engine=current["engine"],
                    status=current["readiness"],
                    seconds=round(time.monotonic() - started, 3),
                    pid=controller.hosts[current["session_id"]].process.pid,
                    ids=ids,
                )
            )
            time.sleep(0.5)
            controller.command("readiness-stop-" + str(index), "STOP")
            wait(controller, lambda: controller.active is None)
            if index == 0 and args.engine == "linked":
                # Inspect the original persisted handoff rather than an inferred UI count.
                wait(
                    controller,
                    lambda: (
                        Path(current["directory"]) / "identity-handoff.json"
                    ).is_file(),
                )
                handoff = json.loads(
                    (Path(current["directory"]) / "identity-handoff.json").read_text()
                )
                ids = [x["id"] for x in handoff["identity"]["tracks"]]
        if args.engine == "linked" and not args.degraded:
            assert (
                ids and steps[0]["pid"] == steps[1]["pid"]
            ), "Linked sealing lost its identity host"
            if "jewel_ids" in steps[0]["status"]:
                assert (
                    steps[0]["status"]["jewel_ids"] == steps[1]["status"]["jewel_ids"]
                )
                assert steps[1]["status"]["identity_reused"]
        wait(
            controller,
            lambda: not store.rows(
                "SELECT * FROM attempts WHERE status IN ('STARTING','RUNNING','STOPPING','FINALIZING')"
            ),
            90,
        )
        report = dict(
            result="PASSED",
            engine=args.engine,
            degraded=args.degraded,
            early_start=args.early_start,
            warm=warm,
            pre_start_attempts=0,
            pre_start_evidence=False,
            pre_start_camera_owned=False,
            steps=steps,
            runtime=str(root),
            physical_camera_test=False,
        )
        output = (
            ROOT
            / "outputs"
            / (
                "readiness-"
                + args.engine
                + (
                    "-degraded"
                    if args.degraded
                    else "-early" if args.early_start else ""
                )
                + ".json"
            )
        )
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        controller.shutdown()
        store.close()


if __name__ == "__main__":
    main()
