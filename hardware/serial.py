"""Linux Arduino transport and the production hardware API client."""

from array import array
from dataclasses import dataclass, field
import errno
import fcntl
import json
import os
from pathlib import Path
import termios
import time
import tty
from urllib.error import HTTPError
import unicodedata

from hardware.virtual import VirtualAdapter


IDENTITY = "HELLO,EMBSYS,1.0"
HEARTBEAT = 1.0
DISCONNECT_TIMEOUT = 3.5
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/serial-panel.local.json"
ACTIONS = {"start": "PRESS", "stop": "PRESS", "reset": "LONG"}


@dataclass(frozen=True)
class SerialSettings:
    device: str = "/dev/embsys-panel"
    buttons: dict = field(default_factory=lambda: dict(start="SW1", stop="SW2", reset="SW3"))
    led_bits: dict = field(default_factory=lambda: dict(ready=0, running=1, fault=2))

    def __post_init__(self):
        if not isinstance(self.device, str) or not Path(self.device).is_absolute():
            raise ValueError("Serial device must be an absolute Linux device path")
        if (not isinstance(self.buttons, dict) or self.buttons.keys() != ACTIONS.keys()
                or any(button not in ("SW1", "SW2", "SW3", "SW4") for button in self.buttons.values())
                or len(set(self.buttons.values())) != 3):
            raise ValueError("Assign START, STOP and RESET to three different buttons from SW1 to SW4")
        if (not isinstance(self.led_bits, dict) or self.led_bits.keys() != {"ready", "running", "fault"}
                or any(type(bit) is not int or bit not in range(3) for bit in self.led_bits.values())
                or len(set(self.led_bits.values())) != 3):
            raise ValueError("Assign READY, RUNNING and FAULT to different LED bits from 0 to 2")

    @classmethod
    def load(cls, path=None):
        explicit = path or os.environ.get("EMBSYS_SERIAL_CONFIG")
        chosen = Path(explicit or CONFIG_PATH)
        if explicit is None and not chosen.exists():
            return cls()
        return cls(**json.loads(chosen.read_text(encoding="utf-8")))


class CommandRejected(Exception):
    """The controller explicitly refused a command."""


def other_openers(fd):
    """Find an already-running local serial test before reconfiguring its TTY."""
    target = os.readlink(f"/proc/self/fd/{fd}")
    ours = str(os.getpid())
    owners = []
    for process in Path("/proc").glob("[0-9]*"):
        if process.name == ours:
            continue
        try:
            for descriptor in (process/"fd").iterdir():
                try:
                    if os.readlink(descriptor) == target:
                        owners.append(process.name)
                        break
                except OSError:
                    pass
        except OSError:
            pass
    return owners


class SerialAdapter(VirtualAdapter):
    """The physical panel uses the same endpoints and command payload as Qt."""

    def __init__(self, url, token=""):
        super().__init__(url, token, timeout=1.)

    def submit(self, command, *, controller_epoch=None):
        headers = {"X-EMBSYS-Controller-Epoch": controller_epoch} if controller_epoch else None
        try:
            return self.request("/api/commands", command.payload(), headers=headers)
        except HTTPError as exc:
            if exc.code not in (400, 401, 403, 409, 422):
                raise
            with exc:
                try:
                    detail = json.loads(exc.read(4096)).get("detail")
                except (ValueError, OSError):
                    detail = None
            raise CommandRejected(f"HTTP {exc.code} {detail or exc.reason}") from exc


class SerialPort:
    """An exclusively owned, raw 115200 8N1 TTY with bounded nonblocking reads."""

    def __init__(self, device):
        self.fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK | os.O_CLOEXEC)
        self.line = bytearray()
        self.discarding = False
        self.exclusive = False
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
            self.exclusive = True
            owners = other_openers(self.fd)
            if owners:
                raise OSError(errno.EBUSY, "Serial device is already open by PID "+", ".join(owners))
            tty.setraw(self.fd, termios.TCSANOW)
            options = termios.tcgetattr(self.fd)
            options[2] &= ~(termios.PARENB | termios.CSTOPB | termios.CSIZE
                            | getattr(termios, "CRTSCTS", 0) | termios.HUPCL)
            options[2] |= termios.CS8 | termios.CLOCAL | termios.CREAD
            options[4] = options[5] = termios.B115200
            termios.tcsetattr(self.fd, termios.TCSANOW, options)
            termios.tcflush(self.fd, termios.TCIOFLUSH)
            # Reset the Nano's serial session to elicit its boot HELLO.
            dtr = array("i", [termios.TIOCM_DTR])
            try:
                fcntl.ioctl(self.fd, termios.TIOCMBIC, dtr)
                time.sleep(.05)
                fcntl.ioctl(self.fd, termios.TIOCMBIS, dtr)
            except OSError as exc:
                if exc.errno not in (errno.ENOTTY, errno.EINVAL):
                    raise
        except BaseException:
            self.close()
            raise

    def read_lines(self):
        try:
            data = os.read(self.fd, 512)
        except BlockingIOError:
            return []
        if data == b"":
            raise OSError("USB serial device disconnected")
        lines = []
        for byte in data:
            if byte == 10:
                if self.line and not self.discarding:
                    try:
                        lines.append(self.line.decode("ascii").removesuffix("\r"))
                    except UnicodeDecodeError:
                        pass
                self.line.clear()
                self.discarding = False
            elif not self.discarding:
                if len(self.line) < 128:
                    self.line.append(byte)
                else:
                    self.line.clear()
                    self.discarding = True
        return lines

    def send(self, message):
        frame = (message + "\n").encode("ascii")
        if os.write(self.fd, frame) != len(frame):
            raise OSError("Incomplete USB serial write")

    def close(self):
        if self.fd is not None:
            try:
                if self.exclusive:
                    fcntl.ioctl(self.fd, termios.TIOCNXCL)
            except OSError:
                pass
            finally:
                os.close(self.fd)
                self.fd = None


def lcd_text(value):
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch if " " <= ch <= "~" and ch != "," else " " for ch in text)
    return " ".join(text.split())[:16]


def panel_state(snapshot, settings, blink_on):
    """Condense the authoritative snapshot to two lines and a physical LED mask."""
    if snapshot is None:
        return 0, "CONTROLLER OFF", "WAIT FOR LINK"
    names = {"purity": "PURITY", "packet": "SEAL", "releasing": "RELEASE"}
    current = snapshot.get("current") or {}
    following = snapshot.get("next") or {}
    engine = names.get((current or following).get("engine"), "EMBSYS SOP")
    loan = (current or following).get("loan_id")
    title = f"{engine} {loan}" if loan else engine
    state = snapshot["state"]
    readiness = snapshot.get("operational_readiness") or {}
    leds = snapshot["leds"]
    instruction = snapshot["instruction"]
    if state in ("STARTING", "RUNNING"):
        if leds.get("ready"):
            detail = "READY - PROCEED"
        elif readiness.get("status") == "UNAVAILABLE" or instruction.startswith("CAMERA UNAVAILABLE"):
            detail = "CAMERA OFFLINE"
        elif readiness.get("degraded"):
            detail = "LIMITED MODE"
        else:
            title = "INIT " + title
            detail = "DO NOT MOVE" if "DO NOT MOVE" in instruction else "INITIALIZING"
    else:
        detail = {
            "IDLE": "NO LOAN QUEUED",
            "READY": "PRESS START" if snapshot["controls"].get("start") else instruction,
            "FINALIZING": "SAVING EVIDENCE",
            "STOPPING": "SAVING EVIDENCE",
            "INTERRUPTED": "HOLD RESET",
            "ERROR": "HOLD RESET" if snapshot["controls"].get("reset") else "CHECK SYSTEM",
        }.get(state, instruction)
    mask = sum(1 << bit for name, bit in settings.led_bits.items()
               if (blink_on if name == "running" and leds.get("blink") else leds.get(name)))
    return mask, lcd_text(title), lcd_text(detail)
