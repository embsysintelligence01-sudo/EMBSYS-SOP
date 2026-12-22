"""Run local branch controls from the agent's Linux account, including offline."""

import argparse
import json
import os
from pathlib import Path
import socket


def request(directory, command):
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(8)
        connection.connect(str(directory / "control.sock"))
        connection.sendall(json.dumps(command).encode() + b"\n")
        with connection.makefile("rb") as stream:
            return json.loads(stream.readline(65536))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(os.environ.get("TVS_AGENT_DIR", "runtime/monitoring/branch")))
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    recording = commands.add_parser("recording")
    recording.add_argument("camera")
    recording.add_argument("setting", choices=("on", "off"))
    inference = commands.add_parser("inference")
    inference.add_argument("setting", choices=("on", "off"))
    args = parser.parse_args()
    command = {"action": args.action}
    if args.action != "status":
        command["value"] = args.setting == "on"
    if args.action == "recording":
        command["camera"] = args.camera
    try:
        response = request(args.directory, command)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Local branch agent unavailable: {exc}\n")
    if not response["ok"]:
        parser.exit(1, response["message"] + "\n")
    print(json.dumps(response["result"], indent=2))


if __name__ == "__main__":
    main()
