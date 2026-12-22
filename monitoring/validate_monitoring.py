"""Local end-to-end smoke and benchmark with synthetic cameras and browser audio."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import av
import httpx
from playwright.sync_api import sync_playwright
import psutil

from .local import request
from .registry import Registry


def wait_for(check, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            result = check()
        except (httpx.HTTPError, KeyError):
            result = None
        if result:
            return result
        time.sleep(0.15)
    raise AssertionError("Condition timed out")


def measure(name, central, agents, hq, seconds):
    processes = [psutil.Process(process.pid) for process in [central, *agents]]
    readers = hq.locator("video").evaluate_all(
        "nodes => nodes.filter(node => node.srcObject).map(node => node.getVideoPlaybackQuality().totalVideoFrames)")
    for process in processes:
        process.cpu_percent()
    start = time.monotonic()
    time.sleep(seconds)
    elapsed = time.monotonic() - start
    final = hq.locator("video").evaluate_all(
        "nodes => nodes.filter(node => node.srcObject).map(node => node.getVideoPlaybackQuality().totalVideoFrames)")
    capture = hq.evaluate("""async () => (await (await fetch('/monitoring/state')).json()).devices
        .map(device => device.state.cameras.map(camera => ({fps: camera.fps, recording: camera.recording.fps})))""")
    return dict(phase=name, capture_fps=[[camera["fps"] for camera in device] for device in capture],
                recording_fps=[camera["recording"] for device in capture for camera in device if camera["recording"]],
                displayed_fps=[round((b-a)/elapsed, 1) for a, b in zip(readers, final)],
                central_cpu_percent=processes[0].cpu_percent(),
                central_ram_mib=round(processes[0].memory_info().rss/1048576, 1),
                agents_cpu_percent=[process.cpu_percent() for process in processes[1:]],
                agents_ram_mib=[round(process.memory_info().rss/1048576, 1) for process in processes[1:]])


def run(root, seconds):
    env = dict(os.environ)
    # Test the application on an OS-assigned port.
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
    site = f"http://127.0.0.1:{port}"
    key = "smoke-hq-" + "a" * 32
    db = root / "test.sqlite3"
    registry = Registry(db)
    controls = dict(TVS_DB=str(db), TVS_SERVER_URL=site, TVS_HQ_KEY=key, TVS_BIND_HOST="127.0.0.1",
                    TVS_BIND_PORT=str(port), TVS_PUBLIC_ORIGINS=site)
    processes = []
    agents = []
    summaries = []

    def launch(module, values, name):
        with (root / f"{name}.log").open("ab") as log:
            proc = subprocess.Popen([sys.executable, "-m", module], env=env | values, stdout=log, stderr=log)
        processes.append(proc)
        return proc

    def central_server():
        proc = launch("monitoring.central", controls, "central")
        wait_for(lambda: httpx.get(site + "/health", timeout=1).status_code == 200)
        return proc

    def sign_in(page, route, access):
        page.goto(site + route)
        page.get_by_label("Access key").fill(access)
        page.get_by_role("button", name="Sign in").click()
        page.wait_for_function("() => document.querySelector('#connection').textContent === 'Connected'")

    try:
        central = central_server()
        for number in range(1, 3):
            name = f"bench-{number}"
            branch = f"branch-{number}"
            token, operator = registry.provision(name, branch, f"Bench {number}")
            if number == 1:
                first_operator = operator
            config = root / f"{name}.json"
            config.write_text(json.dumps({"sop_camera": "camera-1", "cameras": [
                dict(id=f"camera-{camera}", label=f"Camera {camera}", appraiser=f"Appraiser {number}-{camera}",
                     source="test", resolution="640x360", fps=20)
                for camera in range(1, 3)
            ]}))
            agents.append(launch("monitoring.agent", controls | dict(TVS_SERVER_URL=site + "/branch",
                TVS_MACHINE_ID=name, TVS_BRANCH_ID=branch, TVS_AGENT_TOKEN=token, TVS_CAMERAS_FILE=str(config),
                TVS_AGENT_DIR=str(root / name), TVS_SEGMENT_SECONDS="3", TVS_SOP_URL="",
                TVS_MIN_FREE_MIB="32"), name))

        with httpx.Client(base_url=site, headers={"Origin": site}) as branch_api:
            assert branch_api.get("/monitoring/state").status_code == 401
            assert branch_api.post("/monitoring/login", json={"role": "hq", "key": first_operator}).status_code == 401
            assert branch_api.post("/monitoring/login", json={"role": "branch", "key": first_operator}).is_success
            assert [d["machine"] for d in branch_api.get("/monitoring/state").json()["devices"]] == ["bench-1"]
            assert branch_api.post("/monitoring/devices/bench-2", json={"enabled": False}).status_code == 403
            assert branch_api.post("/monitoring/logout", headers={"Origin": "http://untrusted.invalid"}, json={}).status_code == 403

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream",
                                                        "--use-fake-ui-for-media-stream", "--no-sandbox"])
            hq = browser.new_page(permissions=["microphone"])
            hq.on("pageerror", lambda error: print("HQ page error:", error, flush=True))
            hq.on("console", lambda message: print("HQ console:", message.text, flush=True) if message.type in ("warning", "error") else None)
            branch = browser.new_page(permissions=["microphone"])
            sign_in(hq, "/hq", key)
            sign_in(branch, "/branch", first_operator)
            hq.wait_for_function("() => document.querySelector('#online-count').textContent === '2 online'")
            summaries.append(measure("registration_capture_idle", central, agents, hq, seconds))
            print("Registered two devices", flush=True)
            hq.get_by_role("button", name="Bench 1 Online").click()
            hq.wait_for_function("() => document.querySelector('video').videoWidth > 0")
            summaries.append(measure("single_view", central, agents, hq, seconds))
            hq.get_by_role("button", name="Dual").click()
            hq.get_by_label("Camera 2", exact=True).select_option("bench-2/camera-1")
            hq.wait_for_function("() => document.querySelectorAll('video')[1].videoWidth > 0")
            summaries.append(measure("dual_view", central, agents, hq, seconds))
            hq.get_by_role("button", name="Grid").click()
            hq.get_by_label("Camera 3", exact=True).select_option("bench-1/camera-2")
            hq.get_by_label("Camera 4", exact=True).select_option("bench-2/camera-2")
            hq.wait_for_function("() => [...document.querySelectorAll('video')].every(video => video.videoWidth > 0)")
            summaries.append(measure("four_view", central, agents, hq, seconds))
            hq.get_by_role("button", name="Full screen").last.click()
            hq.wait_for_function("() => Boolean(document.fullscreenElement)")
            hq.get_by_role("button", name="Full screen").last.click()
            hq.get_by_role("button", name="Controls", exact=True).first.click()
            hq.get_by_role("button", name="Call branch").click()
            branch.get_by_role("button", name="Accept").click()
            hq.wait_for_function("() => document.querySelector('#call-state').textContent === 'Connected'")
            branch.wait_for_function("() => document.querySelector('#call-state').textContent === 'Connected'")
            for page in (hq, branch):
                page.wait_for_function("() => document.querySelector('audio').srcObject?.getAudioTracks()[0]?.readyState === 'live'")
            branch.get_by_role("button", name="End call").click()
            hq.get_by_role("button", name="Controls", exact=True).last.click()
            hq.get_by_role("button", name="Session recording").click()
            hq.wait_for_function("() => document.querySelector('[data-control=recording]').getAttribute('aria-pressed') === 'true'")
            summaries.append(measure("four_view_and_recording", central, agents, hq, seconds))
            hq.get_by_role("button", name="Live monitoring").click()
            hq.wait_for_function("() => document.querySelector('[data-control=monitoring]').getAttribute('aria-pressed') === 'false'")
            hq.wait_for_function("() => document.querySelectorAll('video')[3].srcObject === null")
            hq.wait_for_function("() => document.querySelector('[data-control=recording]').getAttribute('aria-pressed') === 'true'")
            offline_start = time.time()
            central.terminate()
            central.wait(timeout=15)
            time.sleep(4.2)
            local = request(root / "bench-2", {"action": "status"})
            assert local["ok"] and local["result"]["cameras"][1]["recording"]["active"]
            central = central_server()
            offline_end = time.time()
            hq.wait_for_function("() => document.querySelector('#online-count').textContent === '2 online'")
            hq.wait_for_function("() => document.querySelector('[data-control=recording]').getAttribute('aria-pressed') === 'true'")
            hq.get_by_role("button", name="Session recording").click()
            hq.wait_for_function("() => document.querySelector('[data-control=recording]').getAttribute('aria-pressed') === 'false'")
            session = next((root / "bench-2/recordings/camera-2").iterdir())
            manifest = wait_for(lambda: (data if (data := json.loads((session / "session.json").read_text()))["status"] != "recording" else None))
            assert manifest["status"] == "complete", manifest
            actual_frames = 0
            timestamps = []
            for segment in sorted(session.glob("[0-9]*")):
                stamp = [json.loads(line) for line in (segment / "frames.jsonl").read_text().splitlines()]
                with av.open(str(segment / "video.mkv")) as recorded:
                    decoded = list(recorded.decode(video=0))
                assert len(decoded) == len(stamp)
                assert all((frame.width, frame.height) == (640, 360) for frame in decoded)
                assert [frame.pts for frame in decoded] == [row["pts_ms"] for row in stamp]
                timestamps.extend(row["captured_at"] for row in stamp)
                actual_frames += len(decoded)
            assert actual_frames == manifest["frames"]
            assert sum(offline_start < stamp < offline_end for stamp in timestamps) >= 60
            assert max(b-a for a, b in zip(timestamps, timestamps[1:])) < 0.25
            return dict(phases=summaries, recording=manifest | dict(decoded_frames=actual_frames,
                        outage_seconds=round(offline_end-offline_start, 2),
                        frames_during_outage=sum(offline_start < stamp < offline_end for stamp in timestamps)))
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.terminate()
        for proc in reversed(processes):
            proc.wait(timeout=25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    args = parser.parse_args()
    directory = Path(tempfile.mkdtemp(prefix="tvs-monitoring-validation-"))
    print(f"Validation logs and recordings: {directory}", flush=True)
    results = json.dumps(run(directory, args.seconds), indent=2)
    if args.output:
        args.output.write_text(results + "\n")
    print(results)


if __name__ == "__main__":
    main()
