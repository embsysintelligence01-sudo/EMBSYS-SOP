"""One durable bounded publication per logical session, with explicit inputs."""

import hashlib, json, os, queue, shutil, threading, time
from pathlib import Path
from core.store import now
from services.evidence import publish
from services.report_sources import source_reports
from services.reporting import FORMAT_VERSION


def register_source(store, attempt_id, event):
    with store.transaction() as db:
        row = db.execute(
            "SELECT a.session_id FROM attempts t JOIN activities a ON a.id=t.activity_id WHERE t.id=?",
            (attempt_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Unknown report attempt")
        sid = row[0]
        existing = db.execute(
            "SELECT event FROM report_inputs WHERE attempt_id=?", (attempt_id,)
        ).fetchone()
        encoded = json.dumps(event, sort_keys=True)
        if existing and existing[0] != encoded:
            raise ValueError("Finalized input changed; preserve the original attempt")
        db.execute(
            "INSERT OR IGNORE INTO report_inputs VALUES(?,?,?)",
            (attempt_id, encoded, now()),
        )
        job_id = "session-report-" + sid
        db.execute(
            "INSERT OR IGNORE INTO session_reports(session_id,status,updated) VALUES(?,?,?)",
            (sid, "WAITING_SOURCES", now()),
        )
        db.execute(
            "INSERT OR IGNORE INTO jobs VALUES(?,?,?,?,?,?)",
            (
                job_id,
                attempt_id,
                "REPORT_PUBLICATION",
                "QUEUED",
                json.dumps(dict(version=2, session_id=sid)),
                now(),
            ),
        )
        if not existing:
            db.execute(
                "UPDATE jobs SET status='QUEUED',attempt_id=?,updated=? WHERE id=?",
                (attempt_id, now(), job_id),
            )
            db.execute(
                "UPDATE session_reports SET status='QUEUED',retries=0,next_retry=0,error=NULL,updated=? WHERE session_id=?",
                (now(), sid),
            )
    return job_id


class DurablePublisher:
    MAX_RETRIES = 3

    def __init__(self, store, runtime):
        self.store, self.runtime = store, Path(runtime).resolve()
        self.pending = queue.Queue(maxsize=32)
        self.running, self.thread = False, None
        self.enqueued, self.lock = set(), threading.Lock()

    def start(self):
        self.running = True
        with self.store.transaction() as db:
            outdated = db.execute(
                "SELECT session_id,detail FROM session_reports WHERE status='COMPLETED'"
            ).fetchall()
            for row in outdated:
                if json.loads(row["detail"]).get("format_version") != FORMAT_VERSION:
                    db.execute(
                        "UPDATE jobs SET status='QUEUED',updated=? WHERE id=?",
                        (now(), "session-report-" + row["session_id"]),
                    )
                    db.execute(
                        "UPDATE session_reports SET status='QUEUED',retries=0,next_retry=0 WHERE session_id=?",
                        (row["session_id"],),
                    )
            db.execute(
                "UPDATE session_reports SET status='RETRY',next_retry=0 WHERE status IN ('RUNNING','QUEUED')"
            )
        self.thread = threading.Thread(
            target=self.loop, name="report-publication", daemon=True
        )
        self.thread.start()

    def submit(self, attempt_id, event):
        job = register_source(self.store, attempt_id, event)
        if self.store.rows("SELECT status FROM jobs WHERE id=?", (job,))[0][
            "status"
        ] not in ("COMPLETED", "ERROR"):
            self.schedule(job)
        return job

    def schedule(self, job):
        if not self.running:
            self.execute(job)
            return
        with self.lock:
            if job in self.enqueued:
                return
            self.enqueued.add(job)
        try:
            self.pending.put_nowait(job)
        except queue.Full:
            with self.lock:
                self.enqueued.discard(job)

    def loop(self):
        while self.running or not self.pending.empty():
            queued = True
            try:
                job = self.pending.get(timeout=0.2)
            except queue.Empty:
                if not self.running:
                    return
                rows = self.store.rows(
                    "SELECT j.id FROM jobs j LEFT JOIN session_reports r ON j.id='session-report-'||r.session_id WHERE j.kind='REPORT_PUBLICATION' AND j.status IN ('QUEUED','RUNNING','INTERRUPTED','RETRY') AND COALESCE(r.next_retry,0)<=? ORDER BY j.updated LIMIT 1",
                    (time.time(),),
                )
                if not rows:
                    continue
                job, queued = rows[0]["id"], False
            try:
                self.execute(job)
            finally:
                with self.lock:
                    self.enqueued.discard(job)
                if queued:
                    self.pending.task_done()
                # A second source can arrive while the first registration is
                # being inspected. Recheck after removing the in-flight dedupe.
                if self.running:
                    pending = self.store.rows(
                        "SELECT detail,status FROM jobs WHERE id=?", (job,)
                    )
                    if pending and pending[0]["status"] == "WAITING_SOURCES":
                        sid = json.loads(pending[0]["detail"]).get("session_id")
                        if sid and self._attempts(sid):
                            self._state(sid, "QUEUED")
                            self.schedule(job)

    def _state(self, sid, status, error=None, detail=None, path=None, digest=None):
        with self.store.transaction() as db:
            db.execute(
                "UPDATE jobs SET status=?,updated=? WHERE id=?",
                (status, now(), "session-report-" + sid),
            )
            db.execute(
                "UPDATE session_reports SET status=?,error=?,updated=? WHERE session_id=?",
                (status, error, now(), sid),
            )
            if detail is not None:
                db.execute(
                    "UPDATE session_reports SET detail=?,path=?,digest=?,retries=0,next_retry=0 WHERE session_id=?",
                    (json.dumps(detail), str(path), digest, sid),
                )

    def _attempts(self, sid):
        activities = self.store.rows(
            "SELECT * FROM activities WHERE session_id=? AND status!='CANCELLED' ORDER BY position",
            (sid,),
        )
        selected = []
        for activity in activities:
            rows = self.store.rows(
                "SELECT t.*,r.event FROM attempts t LEFT JOIN report_inputs r ON t.id=r.attempt_id WHERE t.activity_id=? ORDER BY t.ordinal DESC LIMIT 1",
                (activity["id"],),
            )
            if (
                activity["status"] not in ("COMPLETED", "INTERRUPTED", "ERROR")
                or not rows
                or rows[0]["event"] is None
            ):
                return None
            selected.append((activity, rows[0]))
        return selected

    def execute(self, job):
        rows = self.store.rows("SELECT * FROM jobs WHERE id=?", (job,))
        if not rows:
            return
        row = rows[0]
        payload = json.loads(row["detail"])
        if payload.get("version") != 2:
            replacement = register_source(self.store, row["attempt_id"], payload)
            with self.store.transaction() as db:
                db.execute(
                    "UPDATE jobs SET status='SUPERSEDED',updated=? WHERE id=?",
                    (now(), job),
                )
            self.schedule(replacement)
            return
        sid = payload["session_id"]
        state = self.store.rows(
            "SELECT * FROM session_reports WHERE session_id=?", (sid,)
        )[0]
        if state["status"] == "ERROR" and state["retries"] >= self.MAX_RETRIES:
            return
        selected = self._attempts(sid)
        if not selected:
            self._state(sid, "WAITING_SOURCES")
            return
        try:
            manifests, sources = [], []
            for activity, attempt in selected:
                path = Path(attempt["manifest"]).resolve()
                if not path.is_relative_to(self.runtime):
                    raise ValueError("Attempt outside runtime")
                manifest = json.loads(path.read_text())
                manifests.append((path, manifest))
                event = json.loads(attempt["event"])
                refs = event.get("source_reports")
                if refs is None:
                    refs = source_reports(activity["engine"], event.get("reports", {}))
                if not refs:
                    raise FileNotFoundError(
                        "No finalized source report for " + activity["engine"]
                    )
                for ref in refs:
                    ref = dict(ref)
                    source = Path(ref["path"]).resolve()
                    if not source.is_relative_to(self.runtime):
                        raise ValueError("Report outside runtime")
                    ref.update(
                        path=str(source),
                        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    )
                    if not any(
                        s["path"] == ref["path"]
                        and s.get("start_page", 0) == ref.get("start_page", 0)
                        for s in sources
                    ):
                        sources.append(ref)
            session_root = manifests[0][0].parents[2]
            if any(p.parents[2] != session_root for p, _ in manifests):
                raise ValueError("Inconsistent session roots")
            engines = [a["engine"] for a, _ in selected]
            name = (
                "Pledge_Report.pdf"
                if engines == ["purity", "packet"]
                else {
                    "purity": "Purity_Report.pdf",
                    "packet": "Sealing_Report.pdf",
                    "releasing": "Release_Report.pdf",
                }[engines[0]]
            )
            target = session_root / "reports" / name
            target.parent.mkdir(exist_ok=True)
            digest = hashlib.sha256(
                json.dumps(
                    dict(
                        format_version=FORMAT_VERSION,
                        attempts=[t["id"] for _, t in selected],
                        sources=sources,
                        statuses=[
                            (m["workflow_status"], m["evidence_status"])
                            for _, m in manifests
                        ],
                    ),
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            if state["digest"] == digest and target.is_file():
                self._state(sid, "COMPLETED")
                return
            self._state(sid, "RUNNING")
            started = time.monotonic()
            if target.exists():
                self._archive(target, state, selected)
            from services.reporting import build_session_pdf

            session = self.store.rows("SELECT * FROM sessions WHERE id=?", (sid,))[0]
            detail = build_session_pdf(
                target, session, [m for _, m in manifests], sources
            )
            detail.update(
                attempts=[
                    dict(id=t["id"], manifest=str(p))
                    for (_, t), (p, _) in zip(selected, manifests)
                ],
                digest=digest,
                seconds=round(time.monotonic() - started, 4),
            )
            publish(target.parent / "session-report.json", detail)
            for path, manifest in manifests:
                manifest["session_report"] = dict(
                    path=str(target), status="COMPLETED", pages=detail["pages"]
                )
                manifest["common_report"] = manifest[
                    "session_report"
                ]  # Path alias only; no activity PDF copy.
                manifest["report_publication_status"] = "COMPLETED"
                publish(path, manifest)
            self._state(sid, "COMPLETED", detail=detail, path=target, digest=digest)
            with self.store.transaction() as db:
                self.store.event(
                    db,
                    "SESSION_REPORT_PUBLISHED",
                    dict(session_id=sid, path=str(target), pages=detail["pages"]),
                )
        except Exception as exc:
            retries = state["retries"] + 1
            status = "ERROR" if retries >= self.MAX_RETRIES else "RETRY"
            self._state(sid, status, str(exc))
            with self.store.transaction() as db:
                db.execute(
                    "UPDATE session_reports SET retries=?,next_retry=? WHERE session_id=?",
                    (retries, time.time() + min(30, 2**retries), sid),
                )
                self.store.event(
                    db,
                    "REPORT_PUBLICATION_ERROR",
                    dict(session_id=sid, error=str(exc), retry=retries),
                )

    def _archive(self, target, state, selected):
        archive = target.parent / "history" / (state["digest"] or "previous")
        archive.mkdir(parents=True, exist_ok=True)
        preserved = archive / target.name
        if not preserved.exists():
            try:
                os.link(target, preserved)
            except OSError:
                shutil.copy2(target, preserved)
        for old in json.loads(state["detail"]).get("attempts", []):
            path = Path(old["manifest"])
            if path.exists() and old["id"] not in [t["id"] for _, t in selected]:
                manifest = json.loads(path.read_text())
                manifest["session_report"] = dict(
                    path=str(preserved), status="ARCHIVED"
                )
                manifest["common_report"] = manifest["session_report"]
                publish(path, manifest)

    def retry(self, sid):
        with self.store.transaction() as db:
            db.execute(
                "UPDATE session_reports SET retries=0,next_retry=0,status='QUEUED',error=NULL WHERE session_id=?",
                (sid,),
            )
            db.execute(
                "UPDATE jobs SET status='QUEUED',updated=? WHERE id=?",
                (now(), "session-report-" + sid),
            )
        self.schedule("session-report-" + sid)

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(10)
