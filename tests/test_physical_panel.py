"""Exercise the production API and serial protocol through a Linux pseudo-terminal."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import pty
import select
import socket
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest

from core.config import ROOT, Settings
from core.controller import Controller
from core.store import Store
from hardware.interface import HardwareCommand
from hardware.physical_panel import PhysicalPanel
from hardware.serial import CommandRejected, SerialAdapter, SerialPort, SerialSettings, panel_state
from hardware.virtual import VirtualAdapter
from test_production_core import FakeHost


def wait_for(predicate, seconds=5):
    until = time.monotonic()+seconds
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.025)
    raise AssertionError("Timed out waiting for panel or controller state")


class Board:
    """Nano protocol fixture on a real 115200 terminal, with controllable USB loss."""

    def __init__(self, device, *, identity="HELLO,EMBSYS,1.0", stale=True, duplicate_hello=False):
        self.master, slave = pty.openpty()
        path = os.ttyname(slave)
        os.close(slave)
        link = device.with_name(device.name+".new")
        link.symlink_to(path)
        os.replace(link, device)
        self.identity = identity
        self.stale = stale
        self.duplicate_hello = duplicate_hello
        self.online = False
        self.drop_sync_reply = False
        self.ack_state = True
        self.reply_to_ping = True
        self.offline_pings = 0
        self.lines = []
        self.states = []
        self.pings = []
        self.acks = []
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def send(self, line):
        os.write(self.master, (line+"\n").encode("ascii"))

    def press(self, sequence, button, action):
        self.send(f"BTN,{sequence},{button},{action}")

    def run(self):
        synchronized = False
        next_hello = 0.
        buffer = b""
        while not self.halt.is_set():
            try:
                if (not synchronized and time.monotonic() >= next_hello
                        and termios.tcgetattr(self.master)[4] == termios.B115200):
                    if self.halt.wait(.10):
                        break
                    self.send(self.identity)
                    next_hello = time.monotonic()+.6
                if not select.select([self.master], [], [], .04)[0]:
                    continue
                buffer += os.read(self.master, 512)
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    line = line.decode("ascii").rstrip("\r")
                    self.lines.append(line)
                    if line == "SYNC":
                        synchronized = True
                        self.online = False
                        if self.drop_sync_reply:
                            self.drop_sync_reply = False
                            self.send(self.identity)
                            continue
                        if self.stale:
                            self.press(1, "SW1", "PRESS")
                        self.send("SYNCED")
                        if self.duplicate_hello:
                            self.send(self.identity)
                            self.send(self.identity)
                    elif line == "PING":
                        self.pings.append(time.monotonic())
                        if not self.online:
                            self.offline_pings += 1
                            self.send(self.identity)
                        elif self.reply_to_ping:
                            self.send("PONG")
                    elif line.startswith("STATE,"):
                        _, leds, first, second = line.split(",")
                        self.online = True
                        self.states.append((int(leds), first, second))
                        if self.ack_state:
                            self.send("OK,STATE")
                    elif line.startswith("ACK,"):
                        sequence = line.split(",")[1]
                        self.acks.append(sequence)
                        self.send(f"OK,ACK,{sequence}")
            except (OSError, termios.error):
                self.halt.wait(.04)

    def close(self):
        if not self.halt.is_set():
            self.halt.set()
            self.thread.join(1)
            os.close(self.master)


def socket_at(port=0):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    return listener


@contextmanager
def http_server(controller, port=0):
    import uvicorn
    from backend.api import create_app

    listener = socket_at(port)
    port = listener.getsockname()[1]
    config = uvicorn.Config(create_app(controller), lifespan="off", log_level="error", ws="none")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs=dict(sockets=[listener]), daemon=True)
    thread.start()
    try:
        wait_for(lambda: server.started)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(3)
        listener.close()


@contextmanager
def connected_panel(settings, adapter):
    panel = PhysicalPanel(settings, adapter)
    thread = threading.Thread(target=panel.run, daemon=True)
    thread.start()
    try:
        yield panel
    finally:
        panel.halt.set()
        thread.join(4)
        assert not thread.is_alive()


class PhysicalPanelTests(unittest.TestCase):
    def test_led_mapping_and_ascii_display(self):
        snapshot = dict(
            state="RUNNING", current=dict(engine="purity", loan_id="ÅBC,1234567890"), next=None,
            leds=dict(ready=True, fault=True, running=True, blink=True),
            operational_readiness=dict(ready=True, status="READY"), controls={}, instruction="READY - PROCEED",
        )
        settings = SerialSettings(led_bits=dict(ready=2, running=0, fault=1))
        mask, first, second = panel_state(snapshot, settings, blink_on=False)
        self.assertEqual(mask, 6)
        self.assertEqual(second, "READY - PROCEED")
        self.assertLessEqual(len(first), 16)
        self.assertNotIn(",", first)
        self.assertTrue(first.isascii())
        self.assertEqual(panel_state(None, settings, True)[0], 0)
        with self.assertRaises(ValueError):
            SerialSettings(buttons=dict(start="SW1", stop="SW1", reset="SW3"))

    def test_serial_exclusive_owner(self):
        master, slave = pty.openpty()
        path = os.ttyname(slave)
        os.close(slave)
        try:
            first = SerialPort(path)
            try:
                with self.assertRaises(OSError):
                    SerialPort(path)
            finally:
                first.close()
            second = SerialPort(path)
            second.close()
        finally:
            os.close(master)

    def test_port_already_opened_by_a_standalone_program_is_refused(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        path = os.ttyname(slave)
        os.close(slave)
        holder = subprocess.Popen(
            [sys.executable, "-c",
             "import os,sys,time; fd=os.open(sys.argv[1],os.O_RDWR); print('OPEN',flush=True); time.sleep(15)",
             path], stdout=subprocess.PIPE,
        )
        try:
            self.assertEqual(holder.stdout.readline().strip(), b"OPEN")
            with self.assertRaisesRegex(OSError, "already open by PID"):
                SerialPort(path)
        finally:
            holder.terminate()
            holder.communicate(timeout=3)

    def test_unknown_firmware_never_receives_sync_or_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)/"panel"
            board = Board(device, identity="HELLO,OTHER,1.0", stale=False)
            self.addCleanup(board.close)
            with connected_panel(SerialSettings(device=str(device)), SerialAdapter("http://127.0.0.1:1")) as panel:
                wait_for(lambda: panel.port is not None or panel.usb_error is not None)
                if panel.usb_error is None:
                    board.send(board.identity)
                wait_for(lambda: panel.usb_error == "Unknown serial device or firmware protocol")
                self.assertEqual(board.lines, [])
                self.assertFalse(panel.display_ready)

    def test_production_queue_handoff_and_usb_reconnection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root/"queue.sqlite3")
            self.addCleanup(store.close)
            controller = Controller(store, Settings(runtime=root, enabled=("purity", "packet")), FakeHost)
            board = Board(root/"panel")
            self.addCleanup(board.close)
            with http_server(controller) as url, connected_panel(
                SerialSettings(device=str(root/"panel")), SerialAdapter(url)
            ) as panel:
                api = VirtualAdapter(url)
                wait_for(lambda: any("NO LOAN QUEUED" in state for state in board.states))
                wait_for(lambda: time.monotonic() >= panel.arm_after)
                board.press(2, "SW1", "PRESS")
                wait_for(lambda: "2" in board.acks)
                self.assertIsNone(controller.active)

                activity = api.request("/api/queue", dict(loan_id="GL1001", engines=["purity", "packet"]))
                wait_for(lambda: any("PRESS START" in state for state in board.states))
                board.press(3, "SW1", "LONG")
                board.press(4, "SW4", "PRESS")
                wait_for(lambda: {"3", "4"}.issubset(board.acks))
                self.assertIsNone(controller.active)
                board.press(5, "SW1", "PRESS")
                board.press(5, "SW1", "PRESS")
                board.press(6, "SW1", "PRESS")
                wait_for(lambda: controller.active is not None)
                initial = controller.active["attempt_id"]
                self.assertEqual(controller.active["session_id"], activity["session_id"])
                self.assertEqual(controller.active["engine"], "purity")
                host = controller.hosts[activity["session_id"]]
                wait_for(lambda: any("DO NOT MOVE" in state for state in board.states))
                self.assertFalse(any(state[0] & 1 for state in board.states))
                controller.engine_event(host, dict(event="running", attempt_id=initial))
                controller.engine_event(host, dict(event="readiness", attempt_id=initial, status="READY", ready=True))
                wait_for(lambda: any(state[0] & 1 and state[2]=="READY - PROCEED" for state in board.states))
                self.assertEqual(len(store.rows("SELECT id FROM attempts")), 1)

                board.close()
                wait_for(lambda: panel.port is None)
                self.assertEqual(controller.active["attempt_id"], initial)
                self.assertFalse(any(m["command"]=="STOP" for m in host.messages))
                board = Board(root/"panel")
                self.addCleanup(board.close)
                wait_for(lambda: any(state[0] & 1 for state in board.states))
                wait_for(lambda: time.monotonic() >= panel.arm_after)
                self.assertEqual(controller.active["attempt_id"], initial)
                board.press(7, "SW2", "LONG")
                board.press(8, "SW3", "PRESS")
                wait_for(lambda: {"7", "8"}.issubset(board.acks))
                self.assertEqual(controller.active["status"], "RUNNING")
                board.press(9, "SW2", "PRESS")
                wait_for(lambda: controller.active["status"]=="STOPPING")
                wait_for(lambda: any("SAVING EVIDENCE" in state for state in board.states))
                controller.engine_event(host, dict(event="released", attempt_id=initial))
                wait_for(lambda: board.states[-1][2]=="PRESS START" and "SEAL" in board.states[-1][1])
                board.press(10, "SW1", "PRESS")
                wait_for(lambda: controller.active and controller.active["engine"]=="packet")
                second = controller.active["attempt_id"]
                self.assertEqual(controller.active["loan_id"], "GL1001")
                self.assertEqual(controller.active["session_id"], activity["session_id"])
                wait_for(lambda: host.messages[-1].get("attempt_id") == second)
                self.assertIn(initial, host.messages[-1]["history"])
                controller.engine_event(host, dict(event="finished", attempt_id=initial, evidence_status="INCOMPLETE"))
                wait_for(lambda: panel.next_command_snapshot and panel.snapshot_started >= panel.next_command_snapshot)
                board.press(11, "SW3", "LONG")
                wait_for(lambda: controller.active["status"]=="STOPPING")
                self.assertEqual(host.messages[-1]["reason"], "RESET")
                controller.engine_event(host, dict(event="released", attempt_id=second))
                self.assertEqual(store.rows("SELECT status FROM attempts WHERE id=?", (second,))[0]["status"], "FINALIZING")
                controller.engine_event(host, dict(event="finished", attempt_id=second, evidence_status="INCOMPLETE"))
                self.assertEqual(store.rows("SELECT status FROM attempts WHERE id=?", (second,))[0]["status"], "INTERRUPTED")
                wait_for(lambda: any(line=="SYNC" for line in board.lines))
                self.assertIsNone(controller.active)

    def test_bootstrap_waits_for_fresh_snapshot_and_state_ack_despite_duplicate_hello(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)/"panel"
            board = Board(device, duplicate_hello=True)
            self.addCleanup(board.close)
            release = threading.Event()
            requested = threading.Event()

            class DelayedAPI:
                def snapshot(self):
                    requested.set()
                    release.wait(2)
                    return dict(controller_epoch="api1", state="IDLE", instruction="READY",
                                controls=dict(start=True), leds=dict(ready=True))

                def submit(self, command, *, controller_epoch):
                    posts.append(command)

            posts = []
            board.ack_state = False
            with connected_panel(SerialSettings(device=str(device)), DelayedAPI()) as panel:
                wait_for(lambda: panel.sync_at is not None and requested.is_set())
                board.press(12, "SW1", "PRESS")
                wait_for(lambda: "12" in board.acks)
                self.assertEqual(board.states, [])
                self.assertEqual(board.pings, [])
                release.set()
                wait_for(lambda: len(board.states) == 1)
                self.assertEqual(board.states[0], (0, "EMBSYS SOP", "SYNCHRONIZING"))
                board.press(13, "SW1", "PRESS")
                wait_for(lambda: "13" in board.acks)
                self.assertEqual(board.pings, [])
                board.ack_state = True
                board.reply_to_ping = False
                board.send("OK,STATE\nPONG")
                wait_for(lambda: len(board.pings) == 1)
                self.assertFalse(panel.display_ready)
                board.reply_to_ping = True
                board.send("PONG")
                wait_for(lambda: panel.display_ready and time.monotonic() >= panel.arm_after)
                self.assertEqual(board.lines.count("SYNC"), 1)
                self.assertEqual(board.offline_pings, 0)
                self.assertEqual(posts, [])
                board.online = False
                board.send(board.identity)
                wait_for(lambda: board.lines.count("SYNC") == 2 and panel.display_ready)
                self.assertEqual(board.offline_pings, 0)
                self.assertEqual(posts, [])

    def test_unavailable_controller_keeps_cold_boot_offline_until_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)/"panel"
            board = Board(device, duplicate_hello=True)
            self.addCleanup(board.close)
            online = threading.Event()

            class UnavailableAPI:
                def snapshot(self):
                    if not online.is_set():
                        raise OSError("controller unavailable")
                    return dict(controller_epoch="api1", state="IDLE", instruction="READY",
                                controls=dict(start=True), leds=dict(ready=True))

                def submit(self, command, *, controller_epoch):
                    posts.append(command)

            posts = []
            with connected_panel(SerialSettings(device=str(device)), UnavailableAPI()) as panel:
                wait_for(lambda: panel.port is not None)
                board.send(board.identity)
                wait_for(lambda: panel.phase.name == "OFFLINE")
                board.press(21, "SW1", "PRESS")
                wait_for(lambda: "21" in board.acks)
                self.assertEqual(board.lines.count("SYNC"), 1)
                self.assertEqual(board.states, [])
                self.assertEqual(board.pings, [])
                online.set()
                wait_for(lambda: board.lines.count("SYNC") == 2 and panel.display_ready)
                self.assertEqual(posts, [])
                self.assertEqual(board.offline_pings, 0)

    def test_sync_retry_is_timed_when_first_reply_is_lost(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)/"panel"
            board = Board(device)
            self.addCleanup(board.close)
            board.drop_sync_reply = True
            with connected_panel(SerialSettings(device=str(device)), SerialAdapter("http://127.0.0.1:1")) as panel:
                wait_for(lambda: panel.port is not None)
                board.send(board.identity)
                wait_for(lambda: board.lines.count("SYNC") == 1)
                board.send(board.identity)
                board.send(board.identity)
                time.sleep(.2)
                self.assertEqual(board.lines.count("SYNC"), 1)
                wait_for(lambda: panel.sync_at is not None)
                self.assertEqual(board.lines.count("SYNC"), 2)
                self.assertEqual(board.states, [])
                self.assertEqual(board.pings, [])

    def test_lost_heartbeat_reopens_usb_and_requires_fresh_handshake(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)/"panel"
            initial = Board(device)
            self.addCleanup(initial.close)

            class AvailableAPI:
                def snapshot(self):
                    return dict(controller_epoch="api1", state="IDLE", instruction="READY",
                                controls=dict(start=True), leds=dict(ready=True))

            with connected_panel(SerialSettings(device=str(device)), AvailableAPI()) as panel:
                wait_for(lambda: panel.port is not None)
                initial.send(initial.identity)
                wait_for(lambda: panel.display_ready)
                initial.reply_to_ping = False
                wait_for(lambda: panel.usb_error == "Arduino PONG timed out")
                self.assertFalse(panel.display_ready)
                initial.close()
                replacement = Board(device)
                self.addCleanup(replacement.close)
                wait_for(lambda: panel.port is not None)
                replacement.send(replacement.identity)
                wait_for(lambda: panel.display_ready)
                self.assertEqual(replacement.lines.count("SYNC"), 1)
                self.assertEqual(replacement.offline_pings, 0)

    def test_slow_http_cannot_block_ping_and_offline_expiry_disarms(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)/"panel"
            board = Board(device)
            self.addCleanup(board.close)

            class SlowAPI:
                delay = 0.
                posts = []

                def snapshot(self):
                    time.sleep(self.delay)
                    return dict(controller_epoch="api1", state="RUNNING", instruction="READY - PROCEED",
                                current=dict(engine="purity",attempt_id="active"), next=None,
                                controls=dict(start=False,stop=True,reset=True), leds=dict(ready=True,running=True))

                def submit(self, command, *, controller_epoch):
                    self.posts.append(command)
                    return dict(acknowledged=True,command_id=command.command_id,state="STOPPING")

            adapter = SlowAPI()
            with connected_panel(SerialSettings(device=str(device)), adapter):
                wait_for(lambda: any(s[0]&1 for s in board.states))
                adapter.delay = 2.5
                before = len(board.pings)
                wait_for(lambda: len(board.pings)>before)
                wait_for(lambda: board.states[-1]==(0,"CONTROLLER OFF","WAIT FOR LINK"))
                self.assertLess(max(b-a for a,b in zip(board.pings,board.pings[1:])),1.3)
                board.press(10,"SW2","PRESS")
                wait_for(lambda: "10" in board.acks)
                self.assertEqual(adapter.posts, [])
                adapter.delay = 0
                wait_for(lambda: board.states[-1][0]&1)
                self.assertGreaterEqual(board.lines.count("SYNC"),2)
                self.assertEqual(adapter.posts, [])

    def test_restarted_controller_requires_fresh_press_and_stale_epoch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root/"queue.sqlite3")
            self.addCleanup(store.close)
            settings = Settings(runtime=root, enabled=("purity",))
            device = root/"panel"
            board = Board(device)
            self.addCleanup(board.close)
            controller = Controller(store, settings, FakeHost)
            with socket_at() as listener:
                port = listener.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            with connected_panel(SerialSettings(device=str(device)), SerialAdapter(url)) as panel:
                with http_server(controller, port=port):
                    VirtualAdapter(url).request("/api/queue", dict(loan_id="GL300",engines=["purity"]))
                    wait_for(lambda: panel.display_ready)
                    old_epoch = panel.epoch
                wait_for(lambda: board.states and board.states[-1][:2] == (0,"CONTROLLER OFF"))
                board.press(40,"SW1","PRESS")
                wait_for(lambda: "40" in board.acks)
                restarted = Controller(store, settings, FakeHost)
                with http_server(restarted, port=port):
                    api = SerialAdapter(url)
                    with self.assertRaises(CommandRejected):
                        api.submit(HardwareCommand("START",command_id="stale"),controller_epoch=old_epoch)
                    wait_for(lambda: panel.display_ready and panel.epoch != old_epoch and time.monotonic() >= panel.arm_after)
                    self.assertIsNone(restarted.active)
                    self.assertEqual(store.rows("SELECT id FROM attempts"), [])
                    board.press(41,"SW1","PRESS")
                    wait_for(lambda: restarted.active is not None)
                    wait_for(lambda: restarted.last_command is not None)
                    command = HardwareCommand("START",command_id=restarted.last_command)
                    self.assertTrue(api.submit(command,controller_epoch=panel.epoch)["acknowledged"])
                    self.assertEqual(len(store.rows("SELECT id FROM attempts")),1)

    def test_main_production_serial_starts_headless_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            board = Board(root/"panel")
            self.addCleanup(board.close)
            config = root/"arduino.json"
            config.write_text(json.dumps(dict(device=str(root/"panel"))))
            with socket_at() as listener:
                port = listener.getsockname()[1]
            with (root/"main.log").open("w+") as log:
                process = subprocess.Popen(
                    [sys.executable,"main.py","--mode","production","--hardware","serial",
                     "--serial-config",str(config),"--runtime",str(root/"runtime"),"--port",str(port)],
                    env={k:v for k,v in os.environ.items() if k not in ("DISPLAY","WAYLAND_DISPLAY","EMBSYS_API_TOKEN")},
                    stdout=log,stderr=log,cwd=ROOT,
                )
                try:
                    wait_for(lambda: any("NO LOAN QUEUED" in state for state in board.states), seconds=10)
                    state = VirtualAdapter(f"http://127.0.0.1:{port}").snapshot()
                    self.assertEqual(state["hardware"],"serial")
                    self.assertIsNone(state["current"])
                finally:
                    process.terminate()
                    process.wait(8)
                    log.seek(0)
                    self.assertIn("Arduino SYNCED", log.read())

    def test_cold_restart_retains_queue_without_dispatching_stale_press(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            device = root/"panel"
            cfg = SerialSettings(device=str(device))
            settings = Settings(runtime=root, enabled=("purity", "packet"))
            with socket_at() as listener:
                port = listener.getsockname()[1]
            db = root/"queue.sqlite3"
            first_store = Store(db)
            try:
                first = Controller(first_store, settings, FakeHost)
                with http_server(first, port=port) as url:
                    VirtualAdapter(url).request("/api/queue", dict(loan_id="GLBOOT", engines=["purity","packet"]))
            finally:
                first_store.close()
            board = Board(device)
            self.addCleanup(board.close)
            store = Store(db)
            self.addCleanup(store.close)
            restarted = Controller(store, settings, FakeHost)
            with http_server(restarted, port=port) as url, connected_panel(cfg, SerialAdapter(url)) as panel:
                wait_for(lambda: panel.display_ready and "1" in board.acks)
                self.assertIsNone(restarted.active)
                self.assertEqual(len(store.queue()), 2)
                self.assertEqual(store.rows("SELECT id FROM attempts"), [])


if __name__ == "__main__":
    unittest.main()
