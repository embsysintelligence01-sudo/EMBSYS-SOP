#!/usr/bin/env python3
"""Plan or publish phase-2 reports from recorded results; never delete history."""

import argparse, json, sqlite3, sys, time, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.store import Store
from services.jobs import DurablePublisher
from services.ownership import ExclusiveLock
from services.report_sources import source_reports


def migrate(runtime, apply=False, loan=None):
    runtime = Path(runtime).resolve()
    dbpath = runtime / "queue.sqlite3"
    read = sqlite3.connect("file:" + str(dbpath) + "?mode=ro", uri=True)
    read.row_factory = sqlite3.Row
    rows = [
        dict(r)
        for r in read.execute(
            "SELECT a.engine,a.session_id,s.loan_id,t.* FROM activities a JOIN sessions s ON s.id=a.session_id JOIN attempts t ON t.activity_id=a.id WHERE t.manifest IS NOT NULL AND t.ordinal=(SELECT MAX(x.ordinal) FROM attempts x WHERE x.activity_id=a.id) ORDER BY a.position"
        )
    ]
    if loan:
        rows = [r for r in rows if r["loan_id"] == loan]
    if not apply:
        read.close()
        return [
            dict(session_id=r["session_id"], engine=r["engine"], status=r["status"])
            for r in rows
        ]
    # Prevent a migration racing live capture or another authoritative controller.
    with ExclusiveLock(runtime / "controller.lock"):
        backup = runtime / "backups" / ("phase2-" + str(time.time_ns()))
        backup.mkdir(parents=True)
        saved = sqlite3.connect(backup / "queue.sqlite3")
        read.backup(saved)
        saved.close()
        read.close()
        store = Store(dbpath)
        publisher = DurablePublisher(store, runtime)
        out = []
        try:
            for row in rows:
                path = Path(row["manifest"])
                if (
                    row["status"] not in ("COMPLETED", "INTERRUPTED", "ERROR")
                    or not path.is_file()
                ):
                    continue
                manifest = json.loads(path.read_text())
                event = manifest.get("engine_result")
                if not event:
                    continue
                target = backup / "manifests" / path.relative_to(runtime)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                existing = store.rows(
                    "SELECT event FROM report_inputs WHERE attempt_id=?", (row["id"],)
                )
                if existing:
                    event = json.loads(existing[0]["event"])
                else:
                    event = dict(event)
                    result = event.get("reports", {})
                    tests = [
                        dict(
                            jewel_id=j.get("id"),
                            cycle_id=Path(j["record_path"]).parent.name,
                        )
                        for j in result.get("jewels", [])
                        if j.get("record_path")
                    ]
                    event["source_reports"] = source_reports(
                        row["engine"], result, tests
                    )
                publisher.submit(row["id"], event)
            for r in store.rows("SELECT * FROM session_reports ORDER BY updated"):
                if any(x["session_id"] == r["session_id"] for x in rows):
                    out.append(
                        dict(
                            session_id=r["session_id"],
                            status=r["status"],
                            path=r["path"],
                            error=r["error"],
                        )
                    )
            (backup / "migration.json").write_text(json.dumps(out, indent=2) + "\n")
            return out
        finally:
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime/production")
    parser.add_argument("--loan")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(migrate(args.runtime, args.apply, args.loan), indent=2))
