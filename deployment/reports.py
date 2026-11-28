#!/usr/bin/env python3
"""Find authoritative final reports without browsing internal activity folders."""

import argparse, json, sqlite3, subprocess, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime/production")
    parser.add_argument("--loan")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    db = sqlite3.connect(
        "file:" + str(args.runtime / "queue.sqlite3") + "?mode=ro", uri=True
    )
    db.row_factory = sqlite3.Row
    sql = "SELECT s.loan_id,s.id session_id,r.status,r.path,r.error FROM session_reports r JOIN sessions s ON s.id=r.session_id"
    rows = [
        dict(r)
        for r in db.execute(
            sql
            + (" WHERE s.loan_id=?" if args.loan else "")
            + " ORDER BY s.created DESC",
            (args.loan,) if args.loan else (),
        )
    ]
    db.close()
    print(json.dumps(rows, indent=2))
    if args.open:
        final = next(
            (r["path"] for r in rows if r["status"] == "COMPLETED" and r["path"]), None
        )
        if final:
            subprocess.Popen(
                ["xdg-open", final],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=dict(os.environ, GIO_USE_VFS="local"),
            )
        else:
            raise SystemExit("No finalized report available for this selection")
