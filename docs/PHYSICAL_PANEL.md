# Arduino Nano production panel

The Arduino connects to a headless client of the existing EMBSYS-SOP controller. The browser remains the loan queue. The panel uses `GET /api/hardware` and `POST /api/commands` against that controller. Closing the panel or unplugging USB leaves a running engine and its evidence recording under controller ownership.

## Configure the Linux device

Use the stable Arduino link shown by Linux. Use a `by-path` link if the USB adapter supplies no unique serial number, and keep it plugged into the same USB socket.

```bash
ls -l /dev/serial/by-id/ /dev/serial/by-path/
cp -n configs/serial-panel.example.json configs/serial-panel.local.json
nano configs/serial-panel.local.json
```

Set `device` to the actual absolute link. The example uses `/dev/embsys-panel`, which is suitable when the station already provides that udev alias. Stop the standalone hardware test before launching the production panel. The panel takes exclusive tty ownership and rejects a port already open in a visible local process. Linux tty device permissions still apply.

If the service account lacks serial access on Ubuntu, add it to the tty device's group, typically `dialout`, and start a new login session before running the user service. A reboot while the station is idle also refreshes the user service manager's groups.

```bash
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
id embsys
sudo usermod -aG dialout embsys
```

The example maps SW1/D5 PRESS to START, SW2/D6 PRESS to STOP, and SW3/D7 LONG to confirmed RESET. SW4/D8 is reserved. Swap the button names in the JSON to change the mapping. Each command retains its required press type. The LED fields map ready, running, and fault to bits 0, 1, and 2, corresponding to D10, D9, and D4. The configured values are bit positions. The firmware remains the uploaded 115200-baud ASCII version.

## Manual launch

With no active recording, stop the existing user controller before starting a manual controller against the same queue.

```bash
systemctl --user stop embsys-sop.service
runtime/environments/controller/bin/python main.py --mode production --hardware serial \
  --serial-config configs/serial-panel.local.json
```

Open `http://127.0.0.1:8765/` to add the loan and choose its workflow. The controller starts and supervises the physical panel process. The EMBSYS SOP desktop shortcut opens the queue in serial mode and also opens the virtual panel in virtual mode. A serial or network failure does not restart the controller or engine. The panel will rediscover the device at the configured path.

For development with the virtual panel:

```bash
runtime/environments/controller/bin/python main.py --mode production --hardware virtual
# In a separate desktop terminal
python3 ui/virtual_panel.py
```

For an already-running controller, the physical panel can also run as a separate API client. Use that command when the controller is in virtual mode so there is only one serial client.

```bash
runtime/environments/controller/bin/python -m hardware.physical_panel \
  --url http://127.0.0.1:8765 --config configs/serial-panel.local.json
```

## Start at boot without a desktop

The existing controller unit can start the Arduino child in either scope. Install one scope only. The default local config is used automatically. To select a different file, set `EMBSYS_SERIAL_CONFIG` in the existing `configs/service.env`.

User service with lingering:

```bash
python3 deployment/install_service.py --user --hardware serial
loginctl --no-ask-password enable-linger embsys
# Restart an existing controller only when idle
systemctl --user restart embsys-sop.service
systemctl --user status embsys-sop.service
journalctl --user -fu embsys-sop.service
```

System service alternative:

```bash
# Stop and disable the existing user service first, while idle
systemctl --user disable --now embsys-sop.service
sudo python3 deployment/install_service.py --account embsys --hardware serial
sudo systemctl status embsys-sop.service
sudo journalctl -fu embsys-sop.service
```

The service account needs access to the USB serial device and the existing cameras. If the controller is bound to a TLS hostname, run the standalone client against the trusted hostname or use `main.py --serial-url` for the child. The API uses the same bearer token as the virtual panel.

## Protocol and diagnostics

A button line receives an Arduino ACK for serial receipt. Controller acceptance is logged separately with the command ID and returned state. A refused, expired, duplicate, wrong-gesture or reserved button event is logged. A timed-out command is not replayed. The next fresh controller snapshot establishes the current workflow state.

The Nano sends `HELLO`, the panel sends `SYNC`, and the Nano replies `SYNCED`. The panel requests a fresh controller snapshot, sends an initial `STATE` with all LEDs off, and waits for `OK,STATE` before sending its first `PING`. After `PONG` and acknowledgment of the current controller display, the panel can forward new presses. It acknowledges and discards presses buffered during synchronization. Duplicate `HELLO` messages do not restart the handshake. If `SYNCED` is missing after one second, the panel retries `SYNC` once before the handshake times out. Set `EMBSYS_PANEL_DEBUG=1` on the production launch command to log every serial send and receive with its handshake phase.

The serial heartbeat runs every second independently of HTTP while the controller state is fresh. When the controller becomes unavailable after the display has been initialized, the panel clears the LEDs, displays `CONTROLLER OFF` and stops sending `PING` so the firmware's disconnect timeout also takes effect. A cold panel stays offline until it receives a fresh controller snapshot. On recovery it synchronizes again and waits for a new press. A controller instance change invalidates old serial-client commands at the API.

## Validation

The integration tests use a Linux pseudo-terminal with an Arduino protocol fixture, the real production HTTP endpoints and controller, and controlled engine lifecycle events. They cover browser-queue API creation, purity START, readiness LEDs, STOP and background finalization, linked packet START with the same Loan ID, long-press RESET, rejection when the queue is empty, repeated events, USB loss and reconnection, controller restart, and a headless launch of `main.py --hardware serial`. Handshake tests also exercise duplicate `HELLO`, a lost `SYNCED` reply, a delayed initial snapshot, controller unavailability, Arduino reboot, and heartbeat timeout.

```bash
PYTHONPATH=.:tests runtime/environments/controller/bin/python -m unittest \
  test_physical_panel test_production_api test_production_core test_readiness
```

All 46 tests passed. The serial-mode system and user unit templates passed `systemd-analyze verify`. A separate recorded-video run at `runtime/validation/arduino-panel-b71a9d37` used the real purity and packet engines with the pseudo-terminal panel. SW1 started purity and the recorder wrote source frames. Simulated USB loss left that attempt active. After reconnecting, SW2 released purity and the next SW1 started linked packet sealing with the same Loan ID. SW3 LONG was acknowledged as a confirmed RESET.

On December 10, 2026, an isolated production launch verified the corrected handshake on the connected Nano at `/dev/ttyUSB0`. The Nano acknowledged the LEDs-off initial display and the controller's idle display, then returned three consecutive periodic heartbeat replies 1.01 seconds apart after the first `PONG`. The controller reported `IDLE` with START disabled. A second physical test verified that the Nano stayed offline with the controller absent at startup, synchronized when the controller started, and received an LEDs-off `CONTROLLER OFF` state when the controller stopped. USB loss and reconnect were tested with the pseudo-terminal fixture. Live model and camera operation through the physical buttons, visual inspection of the LCD and LEDs, and a mini PC reboot require a bench check.
