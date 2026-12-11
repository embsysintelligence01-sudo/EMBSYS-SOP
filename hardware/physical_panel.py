"""Headless Arduino client for the production controller."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, auto
import logging
import os
import re
import signal
import threading
import time
import uuid

from hardware.interface import HardwareCommand
from hardware.serial import (
    ACTIONS, DISCONNECT_TIMEOUT, HEARTBEAT, IDENTITY, CommandRejected,
    SerialAdapter, SerialPort, SerialSettings, panel_state,
)


LOG = logging.getLogger("embsys.panel")
POLL_INTERVAL = .5
STATE_MAX_AGE = 1.75
USB_RETRY = 1.
HELLO_TIMEOUT = 6.
DRAIN_INTERVAL = .25
EVENT = re.compile(r"BTN,([0-9]{1,10}),(SW[1-4]),(PRESS|LONG)")
INITIAL_DISPLAY = (0, "EMBSYS SOP", "SYNCHRONIZING")


class Handshake(Enum):
    HELLO = auto()
    SYNCED = auto()
    SNAPSHOT = auto()
    STATE_ACK = auto()
    PONG = auto()
    ONLINE = auto()
    OFFLINE = auto()


@dataclass(frozen=True)
class Press:
    command: HardwareCommand
    epoch: str
    context: tuple
    expiration: float
    cancelled: threading.Event


def command_context(snapshot, name):
    if name == "START":
        return ((snapshot.get("next") or {}).get("id"),)
    return ((snapshot.get("current") or {}).get("attempt_id"), snapshot["state"] if not snapshot.get("current") else None)


class PhysicalPanel:
    """One serial loop, one bounded HTTP worker, no acquisition or workflow owner."""

    def __init__(self, settings, adapter, port_factory=SerialPort):
        self.settings = settings
        self.adapter = adapter
        self.port_factory = port_factory
        self.port = None
        self.halt = threading.Event()
        self.http = ThreadPoolExecutor(max_workers=1, thread_name_prefix="panel-api")
        self.work = None
        self.queued = None
        self.last_snapshot = None
        self.snapshot_started = 0.
        self.epoch = None
        self.api_error = None
        self.next_poll = self.next_connect = 0.
        self.usb_error = None
        self.phase = Handshake.HELLO
        self.sync_at = self.deadline = None
        self.sync_retry_at = None
        self.resync = False
        self.guard = threading.Event()
        self.seen = OrderedDict()
        self.last_display = None
        self.display_sent = None
        self.display_ready = False
        self.last_pong = None
        self.next_ping = 0.
        self.arm_after = float("inf")
        self.next_command_snapshot = 0.
        self.actions = {button: (name.upper(), ACTIONS[name])
                        for name, button in settings.buttons.items()}

    def _disarm(self):
        self.guard.set()
        if self.queued is not None:
            LOG.warning("Discarded queued %s after panel synchronization changed", self.queued.command.name)
        self.queued = None
        self.guard = threading.Event()
        self.display_ready = False
        self.arm_after = float("inf")

    def _close_port(self, now, reason):
        self._disarm()
        if self.port is not None:
            self.port.close()
            self.port = None
        self.phase = Handshake.HELLO
        self.sync_at = self.deadline = None
        self.next_connect = now+USB_RETRY
        if reason != self.usb_error:
            LOG.warning("USB panel %s: %s", self.settings.device, reason)
            self.usb_error = reason

    def _sync(self, now):
        self._disarm()
        self.phase = Handshake.SYNCED
        self.sync_at = None
        self.last_display = self.display_sent = None
        self.last_pong = None
        self.resync = False
        self.deadline = now+DISCONNECT_TIMEOUT
        self.sync_retry_at = now+HEARTBEAT
        self._send("SYNC")

    def _send(self, line):
        LOG.debug("Serial TX [%s] %s", self.phase.name, line)
        self.port.send(line)

    def _offline(self, now, clear_display):
        self._disarm()
        self.phase = Handshake.OFFLINE
        self.deadline = None
        self.last_pong = None
        # A board still showing an online state gets one safe update.
        # If bootstrap never sent STATE, the firmware is already offline.
        if clear_display:
            self._write_state(now, panel_state(None, self.settings, False), urgent=True)

    def _snapshot(self, now):
        if self.last_snapshot is not None and now-self.snapshot_started < STATE_MAX_AGE:
            return self.last_snapshot
        return None

    def _api_offline(self, reason):
        if self.api_error != reason:
            LOG.warning("Controller unavailable: %s; LEDs off and panel commands disabled", reason)
        self.api_error = reason
        if self.last_snapshot is not None:
            self._disarm()
            self.resync = True
        self.last_snapshot = None

    def _collect_http(self, now):
        if self.work is None or not self.work[2].done():
            return
        kind, context, job = self.work
        self.work = None
        try:
            response = job.result()
            if kind == "poll":
                if (not isinstance(response, dict) or not isinstance(response.get("controller_epoch"), str)
                        or not response["controller_epoch"]
                        or not isinstance(response.get("state"), str)
                        or not isinstance(response.get("instruction"), str)
                        or not all(isinstance(response.get(k), dict) for k in ("controls", "leds"))):
                    raise ValueError("Invalid hardware state response")
                if now-context >= STATE_MAX_AGE:
                    self._api_offline("state response expired")
                    return
                if self.epoch is not None and self.epoch != response["controller_epoch"]:
                    LOG.info("New controller instance; discarding previous panel state")
                    self._disarm()
                    self.resync = True
                if self.api_error is not None or self.epoch is None:
                    LOG.info("Controller hardware API reachable")
                self.api_error = None
                self.epoch = response["controller_epoch"]
                self.snapshot_started = context
                self.last_snapshot = response
            elif response is None:
                LOG.info("Discarded %s before HTTP dispatch", context.command.name)
            elif (response.get("acknowledged") is True
                    and response.get("command_id") == context.command.command_id):
                LOG.info("Controller acknowledged %s id=%s state=%s",
                         context.command.name, context.command.command_id, response.get("state"))
            else:
                LOG.warning("Controller did not acknowledge %s id=%s",
                            context.command.name, context.command.command_id)
        except CommandRejected as exc:
            LOG.warning("Controller rejected %s id=%s: %s", context.command.name, context.command.command_id, exc)
        except Exception as exc:
            if kind == "poll":
                self._api_offline(str(exc))
            else:
                LOG.warning("Controller acknowledgement unknown for %s id=%s: %s",
                            context.command.name, context.command.command_id, exc)
                self._api_offline(str(exc))
        finally:
            if kind == "command":
                # Never send the next press against the pre-command snapshot.
                self.next_command_snapshot = now
                self.next_poll = now

    def _post(self, press):
        if press.cancelled.is_set() or time.monotonic() >= press.expiration:
            return None
        return self.adapter.submit(press.command, controller_epoch=press.epoch)

    def _schedule_http(self, now):
        if self.work is not None:
            return
        if self.queued is not None:
            press, self.queued = self.queued, None
            state = self._snapshot(now)
            if (state is not None and self.port is not None and self.display_ready
                    and not press.cancelled.is_set() and now < press.expiration
                    and state["controller_epoch"] == press.epoch
                    and state["controls"].get(press.command.name.lower()) is True
                    and command_context(state, press.command.name) == press.context):
                self.work = ("command", press, self.http.submit(self._post, press))
                return
            LOG.warning("Discarded %s before HTTP dispatch; panel state changed", press.command.name)
        if now >= self.next_poll:
            self.next_poll = now+POLL_INTERVAL
            self.work = ("poll", now, self.http.submit(self.adapter.snapshot))

    def _button(self, now, line):
        match = EVENT.fullmatch(line)
        if match is None or self.phase is Handshake.HELLO:
            return
        sequence, button, action = match.groups()
        self._send(f"ACK,{sequence}")
        number = int(sequence)
        if number in self.seen:
            LOG.info("Serial ACK seq=%s; duplicate ignored", sequence)
            return
        self.seen[number] = None
        if len(self.seen) > 256:
            self.seen.popitem(last=False)
        LOG.info("Serial ACK seq=%s %s %s; receipt only", sequence, button, action)
        state = self._snapshot(now)
        if (self.phase is not Handshake.ONLINE or not self.display_ready or now < self.arm_after
                or state is None or self.resync or self.snapshot_started < self.sync_at):
            if now < self.arm_after:
                self.arm_after = max(self.arm_after, now+DRAIN_INTERVAL)
            LOG.info("Discarded seq=%s; panel awaiting fresh synchronization", sequence)
            return
        assigned = self.actions.get(button)
        if assigned is None or assigned[1] != action:
            LOG.info("Ignored seq=%s; reserved button or unconfigured action", sequence)
            return
        name = assigned[0]
        if (self.queued is not None or (self.work and self.work[0] == "command")
                or self.snapshot_started < self.next_command_snapshot):
            LOG.info("Ignored %s seq=%s; waiting for previous command state", name, sequence)
            return
        if state["controls"].get(name.lower()) is not True:
            LOG.info("Rejected %s seq=%s; controller disallows this action (%s)", name, sequence, state["instruction"])
            return
        command = HardwareCommand(name, confirmed=name == "RESET", command_id="pcb-"+uuid.uuid4().hex)
        self.queued = Press(command, state["controller_epoch"], command_context(state, name),
                            min(now+STATE_MAX_AGE, self.snapshot_started+STATE_MAX_AGE), self.guard)

    def _line(self, now, line):
        LOG.debug("Serial RX [%s] %s", self.phase.name, line)
        if line == IDENTITY:
            if self.phase is not Handshake.HELLO and (
                self.phase is not Handshake.ONLINE or now < self.arm_after
            ):
                LOG.debug("Ignoring buffered HELLO during synchronization")
                return
            LOG.info("Identified %s at %s", IDENTITY, self.settings.device)
            self.seen.clear()
            self._sync(now)
        elif line.startswith("HELLO,"):
            raise OSError("Unknown serial device or firmware protocol")
        elif self.phase is not Handshake.HELLO:
            if line == "SYNCED" and self.phase is Handshake.SYNCED:
                self.phase = Handshake.SNAPSHOT
                self.sync_at = now
                self.deadline = now+DISCONNECT_TIMEOUT
                self.next_poll = now
                LOG.info("Arduino SYNCED; waiting for fresh controller state before first STATE")
            elif line == "PONG" and self.phase in (Handshake.PONG, Handshake.ONLINE):
                self.last_pong = now
                if self.phase is Handshake.PONG:
                    self.phase = Handshake.ONLINE
                    self.deadline = None
                    self.arm_after = now+DRAIN_INTERVAL
                    LOG.info("Arduino heartbeat established after initial STATE")
            elif line == "OK,STATE" and self.display_sent is not None:
                self.display_sent = None
                if self.phase is Handshake.ONLINE and not self.display_ready:
                    self.display_ready = True
                    self.arm_after = now+DRAIN_INTERVAL
                    LOG.info("Physical panel synchronized with the controller")
            elif line.startswith("BTN,"):
                self._button(now, line)
            elif line.startswith("OK,ACK,"):
                LOG.debug("Firmware confirmed serial receipt acknowledgement: %r", line)
            elif line.startswith("ERR,"):
                LOG.warning("Arduino error: %r", line[4:])

    def _write_state(self, now, desired, urgent=False):
        if desired != self.last_display and (self.display_sent is None or urgent):
            mask, line1, line2 = desired
            self._send(f"STATE,{mask},{line1},{line2}")
            self.last_display = desired
            self.display_sent = now

    def _serial(self, now):
        if self.port is None:
            if now < self.next_connect:
                return
            self.port = self.port_factory(self.settings.device)
            self.deadline = now+HELLO_TIMEOUT
            LOG.info("Opened %s at 115200; waiting for Arduino identity", self.settings.device)
        for line in self.port.read_lines():
            self._line(now, line)
        state = self._snapshot(now)
        if self.phase is Handshake.SNAPSHOT:
            if state is not None and self.snapshot_started >= self.sync_at:
                LOG.debug("Fresh controller snapshot received after SYNCED")
                self.resync = False
                self.phase = Handshake.STATE_ACK
                self.deadline = now+DISCONNECT_TIMEOUT
                self._write_state(now, INITIAL_DISPLAY)
            elif now >= self.deadline:
                LOG.warning("Fresh controller state timed out; waiting offline")
                self._offline(now, clear_display=False)
            return
        if self.phase is Handshake.OFFLINE:
            if state is not None:
                self._sync(now)
            return
        if self.deadline is not None and now >= self.deadline:
            raise OSError(f"Arduino handshake timed out waiting for {self.phase.name}")
        if self.phase is Handshake.SYNCED:
            if self.sync_retry_at is not None and now >= self.sync_retry_at:
                self.sync_retry_at = None
                LOG.debug("Retrying SYNC once after missing SYNCED")
                self._send("SYNC")
            return
        if self.phase is Handshake.HELLO:
            return
        if state is None:
            self._offline(now, clear_display=True)
            return
        if self.resync:
            self._sync(now)
            return
        if self.phase is Handshake.STATE_ACK:
            if self.display_sent is None:
                self.phase = Handshake.PONG
                self.deadline = now+DISCONNECT_TIMEOUT
                self._send("PING")
                self.next_ping = now+HEARTBEAT
            return
        if self.last_pong is not None and now-self.last_pong >= DISCONNECT_TIMEOUT:
            raise OSError("Arduino PONG timed out")
        if now >= self.next_ping:
            self._send("PING")
            self.next_ping = now+HEARTBEAT
        if self.phase is Handshake.ONLINE:
            if self.display_sent is not None and now-self.display_sent >= DISCONNECT_TIMEOUT:
                raise OSError("Arduino STATE acknowledgement timed out")
            self._write_state(now, panel_state(state, self.settings, int(now/.5)%2 == 0))

    def tick(self):
        now = time.monotonic()
        self._collect_http(now)
        if self.last_snapshot is not None and self._snapshot(now) is None:
            self._api_offline("hardware state expired")
        try:
            self._serial(now)
        except OSError as exc:
            self._close_port(now, str(exc))
        self._schedule_http(now)

    def close(self):
        self._disarm()
        if self.port is not None:
            try:
                if self.phase in (Handshake.STATE_ACK, Handshake.PONG, Handshake.ONLINE):
                    self._send("STATE,0,CONTROLLER OFF,WAIT FOR LINK")
            except OSError:
                pass
            finally:
                self.port.close()
                self.port = None
        self.http.shutdown(wait=True, cancel_futures=True)

    def run(self, parent_pid=None):
        try:
            while not self.halt.is_set() and (parent_pid is None or os.getppid() == parent_pid):
                self.tick()
                self.halt.wait(.04)
        finally:
            self.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--config")
    parser.add_argument("--debug", action="store_true", help="Log each serial handshake message")
    parser.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    debug = args.debug or os.environ.get("EMBSYS_PANEL_DEBUG") == "1"
    logging.basicConfig(level=logging.DEBUG if debug else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = SerialSettings.load(args.config)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    panel = PhysicalPanel(settings, SerialAdapter(args.url, os.environ.get("EMBSYS_API_TOKEN", "")))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: panel.halt.set())
    panel.run(args.parent_pid)


if __name__ == "__main__":
    main()
