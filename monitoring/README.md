# TVS Credit Central Monitoring System

The central FastAPI service hosts **`/hq`** and **`/branch`**. The HQ dashboard manages the device registry and opens one, two or four live camera feeds. The branch page shows its assigned device and handles incoming audio calls. Both use WebRTC signaling adapted from EMBSYS Tailnet Call Lab. Video travels from the branch agent to HQ, and call audio travels between the two browsers. FastAPI relays signaling and commands and stores device identity and status in SQLite.

Each branch mini PC runs one agent under the existing SOP service account. The agent opens each configured physical camera once. Streaming uses the newest frame, recording writes to local disk, and the opt-in SOP adapter reads the primary camera over a local Unix socket. The SOP controller remains independent and keeps its existing queue, model and hardware controls.

## Installation

The commands below assume Ubuntu, Python 3.10 or newer, and a checkout of this repository. Run the service commands under the Linux account that will run the corresponding service. The branch account must already have camera and physical panel access as applicable. Install Ubuntu packages `python3-venv`, `ffmpeg`, and `v4l-utils` on branches with USB cameras. FFprobe is used for field recording checks. Install the existing SOP environments and model assets using [the production installation guide](../docs/PRODUCTION_INSTALLATION.md) before enabling shared SOP inference.

From the repository root on each host:

```bash
install -d -m 700 "$HOME/.config/tvs-monitoring" "$HOME/.local/share/tvs-monitoring" "$HOME/.config/systemd/user"
ln -s "$PWD" "$HOME/.local/share/tvs-monitoring/source"
```

### Central server

```bash
python3 -m venv "$HOME/.local/share/tvs-monitoring/central-venv"
"$HOME/.local/share/tvs-monitoring/central-venv/bin/pip" install -r monitoring/requirements-central.txt
install -m 600 monitoring/systemd/central.env.example "$HOME/.config/tvs-monitoring/central.env"
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'
```

Set `TVS_HQ_KEY` in `central.env` to the generated key and share it with authorized HQ operators. Use an absolute `TVS_DB` path if services will run from different checkouts. Provision each machine once from the central checkout:

```bash
set -a
. "$HOME/.config/tvs-monitoring/central.env"
set +a
"$HOME/.local/share/tvs-monitoring/central-venv/bin/python" -m monitoring.registry add --branch branch-01 --machine bench-01 --label "Branch 01 · Bench 01"
```

Store the printed agent token on that mini PC and give the separate branch operator access key to its operator. Each physical machine has its own machine ID and credentials. A branch ID identifies the site and can be reused for additional machines at that site. The registry persists across central restarts. HQ can rename or disable a machine in the dashboard, or use `python -m monitoring.registry disable MACHINE` and `enable MACHINE` from the central environment. Preserve the SQLite database with SQLite's backup facility when upgrading or moving central hosts.

```bash
install -m 644 monitoring/systemd/tvs-central.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable --now tvs-central.service
sudo loginctl enable-linger "$(id -un)"
journalctl --user -u tvs-central.service -f
```

### Branch agent

```bash
python3 -m venv "$HOME/.local/share/tvs-monitoring/branch-venv"
"$HOME/.local/share/tvs-monitoring/branch-venv/bin/pip" install -r monitoring/requirements-agent.txt
install -m 600 monitoring/systemd/branch.env.example "$HOME/.config/tvs-monitoring/branch.env"
```

Set `TVS_SERVER_URL` to the central URL ending in `/branch`. Use the same URL for all branch machines. Copy the provisioned Machine ID, Branch ID and agent token into the corresponding settings. Start with `monitoring/systemd/cameras.test.json` and an empty `TVS_SOP_URL` to check connectivity without opening a physical camera. Once HQ shows the device online, select the test feed and verify video. The branch operator signs in at `/branch` using the branch operator key.

For a physical installation, copy [the USB camera example](systemd/cameras.usb.example.json) to a private configuration file and point `TVS_CAMERAS_FILE` at it. Each camera accepts a USB device index or RTSP URL. Use one entry per physical camera, assign an appraiser label per entry, and set `sop_camera` to the bench camera. Match the SOP resolution, framing and calibration to the actual capture. Commission the purity, sealing and releasing ROIs at that format before a production run. Stop the agent before opening an existing stand-alone camera calibration tool.

```bash
install -m 644 monitoring/systemd/tvs-branch-agent.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable --now tvs-branch-agent.service
sudo loginctl enable-linger "$(id -un)"
journalctl --user -u tvs-branch-agent.service -f
```

For a foreground run, source the relevant environment file with `set -a` as above and run the respective interpreter with `-m monitoring.central` or `-m monitoring.agent` from the checkout.

### Branch-side SOP

Configure the same **absolute** `EMBSYS_SHARED_CAMERA_SOCKET` and `EMBSYS_INFERENCE_GATE` paths in `branch.env` and in the SOP service's environment file. The repository's SOP user unit reads `configs/service.env`. Both services must run as the same branch Linux user. For example, use paths under the local branch data directory:

```dotenv
EMBSYS_SHARED_CAMERA_SOCKET=/absolute/branch-data/camera.sock
EMBSYS_INFERENCE_GATE=/absolute/branch-data/inference.json
```

In `branch.env` set `TVS_SOP_URL=http://127.0.0.1:8765` and copy in the existing `EMBSYS_API_TOKEN` if the local controller requires one. Start the existing SOP service with its configured virtual or serial panel and restart the agent. A new branch starts with inference off. Enabling it in HQ authorizes the normal local START from the existing panel and queue. Disabling it requests normal STOP on the active attempt, prevents new START and queued model preloading, and lets SOP finish evidence and reports. The SOP web queue and existing hardware controls continue to run locally when central is unavailable.

To run the original standalone SOP camera path, stop the agent, remove the two shared integration variables from the SOP environment and restart SOP. Recorded replay likewise uses the standalone environment.

### Localhost, LAN and Tailscale

| Mode | Central environment | Branch and browser access |
|---|---|---|
| Local smoke test | `TVS_BIND_HOST=127.0.0.1`, `TVS_BIND_PORT=8780` | Use `http://localhost:8780/branch` and `/hq`. |
| LAN | Bind to the LAN interface or `0.0.0.0`. Set `TVS_SERVER_URL` and `TVS_PUBLIC_ORIGINS` to the actual browser origin. | HTTP suffices for test video and signaling. For browser microphones and production access, use HTTPS with a LAN DNS name and a certificate trusted by both browsers and agents. Set `TVS_TLS_CERT` and `TVS_TLS_KEY`, or use a trusted reverse proxy with WebSocket support. |
| Tailscale HTTPS | Bind to loopback, set `TVS_SERVER_URL` and `TVS_PUBLIC_ORIGINS` to the Serve HTTPS origin including any non-default port. | After verifying the port is unused, run `sudo tailscale serve --bg --https=8443 http://127.0.0.1:8780` on the central machine. Open the resulting HTTPS address with `/hq` or `/branch` and use the same HTTPS branch URL in the agents. |

`TVS_PUBLIC_ORIGINS` accepts comma-separated exact origins without a path. For non-local deployments, allow only the actual LAN or tailnet HTTPS origin used by operators. Restrict access to approved workstations and branches through the deployment's private network policy. WebRTC uses direct host candidates by default. If endpoints can sign in but media fails, verify peer UDP reachability and configure a private TURN service with `TVS_AGENT_ICE_SERVERS` and `TVS_BROWSER_ICE_SERVERS`. Both take JSON arrays of `RTCIceServer` objects. Browser ICE credentials are visible to authenticated operators, so use deployment-scoped credentials.

## Operation and recordings

Choose a branch machine in Devices, filter by appraiser, or select cameras directly from the individual viewing tiles. Click a tile's Controls button to select it for the monitoring and recording switches. SOP and audio controls address the selected machine. A branch operator accepts or declines an audio call using the branch page. Camera viewing requires no HQ camera or microphone access. Audio calls request microphone access at both ends.

Recording stays branch-local when HQ closes the dashboard, monitoring is switched off, or the central server is unavailable. A control is confirmed only after the branch applies it. The dashboard shows last reported state for disconnected branches. Devices reconnect automatically and prompt the dashboard to re-open selected live streams. An audio call needs to be placed again after a connection loss.

The branch service account can also manage recording and inference without the central server:

```bash
"$HOME/.local/share/tvs-monitoring/branch-venv/bin/python" -m monitoring.local --directory runtime/monitoring/bench-01 status
"$HOME/.local/share/tvs-monitoring/branch-venv/bin/python" -m monitoring.local --directory runtime/monitoring/bench-01 recording bench on
"$HOME/.local/share/tvs-monitoring/branch-venv/bin/python" -m monitoring.local --directory runtime/monitoring/bench-01 recording bench off
"$HOME/.local/share/tvs-monitoring/branch-venv/bin/python" -m monitoring.local --directory runtime/monitoring/bench-01 inference on
```

The recorder writes unannotated, lossless FFV1 video at the captured resolution into `TVS_RECORDING_DIR/<camera>/<session>/`. Each finalized segment contains `video.mkv`, `frames.jsonl` with source sequence and capture timestamps, and `segment.json` with dimensions and counts. `session.json` identifies branch, machine, camera and configured appraiser and records drops and completion status. Use finalized segments and the frame index for future offline extraction and annotation. Recording contains camera video only. During a camera interruption, capture resumes into the same session with a timestamp gap. After an agent restart, a previously enabled recording starts a new session. Incomplete segments are retained under hidden `.partial` directories for inspection; the free-space floor reports failure without deleting existing evidence.

To check a segment:

```bash
ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,width,height,nb_read_frames -of json /path/to/video.mkv
ffmpeg -v error -i /path/to/video.mkv -f null -
```

## Validation and rollback

Run the browser smoke benchmark with the central and branch requirements installed in one test environment, plus Playwright and Chromium:

```bash
python -m pip install -r monitoring/requirements-central.txt -r monitoring/requirements-agent.txt playwright
python -m playwright install chromium
python -m monitoring.validate_monitoring --output /tmp/tvs-monitoring-metrics.json
python -m unittest monitoring.test_shared_branch -v
```

The harness runs two branch agents with four synthetic feeds. It checks role permissions, registration, reconnection, viewing layouts, full screen, audio negotiation, and recording through a central-server outage. It then decodes the segments and checks source timestamps and frame counts. See [local measurements](BENCHMARKS.md) for results and field-validation limits.

The baseline archives for this workspace are in `runtime/backups/tvs-monitoring-baseline/`. The full SOP archive and separate Tailnet Call Lab archive preserve the original projects. The small SOP integration archive contains the original files modified for this work. Keep the backups private. Verify their checksums before extracting to a new directory for rollback or source comparison. The SOP archive includes the repository state and staged work as captured before integration.

```bash
sha256sum -c runtime/backups/tvs-monitoring-baseline/SHA256SUMS
mkdir -p /tmp/tvs-sop-restore /tmp/tvs-call-lab-restore
tar -xf runtime/backups/tvs-monitoring-baseline/EMBSYS-SOP.tar -C /tmp/tvs-sop-restore
tar -xf runtime/backups/tvs-monitoring-baseline/Tailnet-Call-Lab.tar -C /tmp/tvs-call-lab-restore
```

To stop monitoring while leaving SOP installed, disable the two monitoring units on their respective hosts with `systemctl --user disable --now` and switch the SOP service back to its standalone environment. Recordings and registry data remain on disk.
