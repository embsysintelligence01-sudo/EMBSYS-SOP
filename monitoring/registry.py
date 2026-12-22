"""Persistent device provisioning and browser sessions."""

import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
SESSION_SECONDS = 12 * 3600


def identifier(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("IDs must have 1–64 letters, digits, underscores or hyphens")
    return value


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class Registry:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("TVS_DB", "runtime/monitoring/central.sqlite3"))
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS devices (
                    machine TEXT PRIMARY KEY, branch TEXT NOT NULL, label TEXT NOT NULL,
                    agent TEXT NOT NULL UNIQUE, operator TEXT NOT NULL UNIQUE,
                    enabled INTEGER NOT NULL DEFAULT 1, seen REAL, state TEXT
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY, role TEXT NOT NULL, machine TEXT, expires REAL NOT NULL
                );
            """)

    @contextlib.contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=3)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def provision(self, machine, branch, label):
        identifier(machine)
        identifier(branch)
        agent, operator = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        with self.connection() as db:
            db.execute("INSERT INTO devices(machine,branch,label,agent,operator) VALUES(?,?,?,?,?)",
                       (machine, branch, label[:100], digest(agent), digest(operator)))
        return agent, operator

    def set_enabled(self, machine, enabled):
        with self.connection() as db:
            updated = db.execute("UPDATE devices SET enabled=? WHERE machine=?", (enabled, machine))
            if not updated.rowcount:
                raise ValueError("Unknown machine")
            if not enabled:
                db.execute("DELETE FROM sessions WHERE machine=?", (machine,))

    def rename(self, machine, label):
        with self.connection() as db:
            if not db.execute("UPDATE devices SET label=? WHERE machine=?", (label, machine)).rowcount:
                raise ValueError("Unknown machine")

    def device(self, machine, branch, token):
        with self.connection() as db:
            return db.execute(
                "SELECT machine FROM devices WHERE machine=? AND branch=? AND agent=? AND enabled=1",
                (machine, branch, digest(token)),
            ).fetchone()

    def enabled(self, machine):
        with self.connection() as db:
            return bool(db.execute("SELECT 1 FROM devices WHERE machine=? AND enabled=1", (machine,)).fetchone())

    def branch_login(self, token):
        with self.connection() as db:
            row = db.execute("SELECT machine FROM devices WHERE operator=? AND enabled=1",
                             (digest(token),)).fetchone()
            return row["machine"] if row else None

    def session(self, role, machine):
        token = secrets.token_urlsafe(32)
        with self.connection() as db:
            db.execute("DELETE FROM sessions WHERE expires<?", (time.time(),))
            db.execute("INSERT INTO sessions VALUES(?,?,?,?)",
                       (digest(token), role, machine, time.time() + SESSION_SECONDS))
        return token

    def principal(self, token):
        if not token or len(token) > 128:
            return None
        with self.connection() as db:
            return db.execute("SELECT role,machine FROM sessions WHERE token=? AND expires>?",
                              (digest(token), time.time())).fetchone()

    def logout(self, token):
        with self.connection() as db:
            db.execute("DELETE FROM sessions WHERE token=?", (digest(token),))

    def devices(self, machine=None):
        sql = "SELECT machine,branch,label,enabled,seen,state FROM devices"
        with self.connection() as db:
            if machine is not None:
                return db.execute(sql + " WHERE machine=?", (machine,)).fetchall()
            return db.execute(sql + " ORDER BY branch,label,machine").fetchall()

    def heartbeat(self, machine, stamp, state):
        with self.connection() as db:
            db.execute("UPDATE devices SET seen=?,state=? WHERE machine=?", (stamp, state, machine))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("--machine", required=True)
    add.add_argument("--branch", required=True)
    add.add_argument("--label", required=True)
    for action in ("enable", "disable"):
        command = commands.add_parser(action)
        command.add_argument("machine")
    args = parser.parse_args()
    os.umask(0o077)
    registry = Registry()
    try:
        if args.command == "add":
            agent, operator = registry.provision(args.machine, args.branch, args.label)
            print(f"TVS_AGENT_TOKEN={agent}\nBranch operator access key: {operator}")
        else:
            registry.set_enabled(args.machine, args.command == "enable")
            print(f"{args.machine}: {args.command}d")
    except (ValueError, sqlite3.IntegrityError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
