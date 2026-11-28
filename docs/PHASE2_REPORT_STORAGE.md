# Phase 2: session reports and evidence storage

Implemented on `integration/production-controller-20261128`. Recovery baseline:
`backup/pre-phase2-20261128`; the previously ignored evidence modules also have a
local source archive at `runtime/backups/phase2-evidence-source.tar.gz`.

## Report designs and scope

The existing purity, sealing and release renderers, colours, fonts, image grids,
timestamps, predictions and video buttons are preserved. Their source pages are
appended without rendering or restyling. A simple navy/teal EMBSYS summary uses
Helvetica and the existing palette. Original detection, tracking, preprocessing,
confidence thresholds, identity matching and evidence verification are unchanged.

Final authoritative filenames:

| Selected activities in one logical session | Final PDF |
|---|---|
| Purity only | `Purity_Report.pdf` |
| Sealing only | `Sealing_Report.pdf` |
| Linked purity and sealing | `Pledge_Report.pdf` |
| Release | `Release_Report.pdf` |

Purity finishes its original report in the background. Its source reference is
registered durably and the linked publication waits in `WAITING_SOURCES` until
sealing has also finalized. The merger then appends purity followed by sealing,
with one common summary at the front. It never recursively searches result
dictionaries for PDF fields. Engine adapters supply explicit source descriptors.

Compact purity storage has a session overview and separate immutable per-cycle
PDFs. Every recorded cycle supplies its deterministic source reference. The
merger retains the session overview and all per-cycle evidence/detail pages,
excluding only each compact report's repeated first overview. Full-report buttons
become internal PDF page links where their target is included in the merge.
The existing sealing renderer's own testing-summary pages remain intact; it does
not attach a second full purity PDF. No production `jewel_testing_report.pdf`,
`0_report.pdf` or per-activity `activity-report.pdf` copies are newly created.
Independent development retains the original exporter defaults and interfaces.

## Storage

New sessions use local IST date/time and the full unique session identifier:

```text
runtime/production/
  queue.sqlite3
  sessions/<Loan ID>/<YYYYMMDD-HHMMSS>_<pledge-or-release_ID>/
    purity-testing/attempt_<ID>/
      activity.json
      engine_result.json
      identity*.json
      purity/sessions/<original engine session>/...
    packet-sealing/attempt_<ID>/
      activity.json
      engine_result.json
      sealing/<original engine session>/...
    reports/
      Pledge_Report.pdf
      session-report.json
      history/<previous publication digest>/...  # only if a final is superseded
```

Release uses `packet-releasing/attempt_<ID>/release/...` in a separate release
session. Its summary retains the historical pledge ID or explicitly records
missing linkage. Release never inherits live pledge tracking state.

Existing session directories are not renamed. Existing reports, old publication
copies, images, clips and uncertain recordings are not deleted. New final PDFs
are authoritative through the `session_reports` ledger and `session-report.json`;
legacy activity PDFs remain historical artifacts. Reset creates a distinct attempt.
If a newer attempt supersedes an already published final, the old final is
preserved in history and its historical attempt pointer is retained.
Relative video links are rebased for the historical PDF's location; historical
attempt reports can also be exported with their original media.

Native capture buffers, `.work`, `.simple-staging` and pending-recovery files stay
in the original engine processing locations, separate from the final report
directory. Original verified archive/retention policies remain authoritative.
Source PDFs are retained because source retention receipts may depend on them.
No source PDF is deleted merely because merging succeeded. Dot-prefixed merger
and export staging files are removed after successful atomic publication or error.

## Publication and recovery

`report_inputs` stores immutable completion results by attempt. `session_reports`
stores publication status, path, selected inputs, source hashes, version, page
counts, elapsed time and errors. One `REPORT_PUBLICATION` job per session is
identified by a deterministic unique primary key. Repeated completion commands
do not create duplicate jobs or rewrite an unchanged final PDF.

One bounded background worker, with a 32-item admission queue and lazy durable
backlog, performs publication. Missing sources or failed writes retry at most
three times with bounded delays, then remain `ERROR` for explicit repair/retry.
Queued and interrupted jobs resume after restart; renderer-version upgrades
rebuild from retained inputs without deleting the old final. A late-arriving
source cannot strand the job in a waiting transition.

Execution status, original engine evidence status and publication status remain
separate. `COMPLETED` publication means the report exists, not that SOP evidence
passed. Failed/missing evidence never becomes a successful SOP result through
merging. A real pre-existing purity result disagreed with its source PDF audit:
the ledger said VERIFIED but the PDF said REVIEW REQUIRED. The summary flags
that disagreement for review and retains the original engine value as provenance;
neither source reports nor engine verification records are rewritten.

PDFs are written to a temporary file, checked, fsynced and atomically replaced.
All local video targets must exist within the logical session. Images, content
streams, geometry and original page order are preserved. The controller updates
only engine-finalization jobs on engine completion; it cannot prematurely mark
publication complete. A shared host is retained while any linked attempt is still
finalizing, including late purity finalization after sealing acquisition stops.
Publication waiting or failure does not block admission of the next ready loan.

## Find, open, export and migrate

The browser remains queue-only. Find the latest authoritative report by Loan ID:

```bash
cd /home/embsys/Desktop/EMBSYS-SOP
python3 deployment/reports.py --loan DEMO-LOAN-001
python3 deployment/reports.py --loan DEMO-LOAN-001 --open
```

The open command uses the local GIO filesystem backend to avoid optional network
mount discovery when viewing a local report. It does not alter system settings.

Export a complete transferable package, rather than sending only the PDF:

```bash
runtime/environments/controller/bin/python deployment/export_report.py \
  /absolute/path/to/Pledge_Report.pdf /absolute/path/to/new-export-folder
```

The package contains one final PDF, one copy of each explicitly linked media file,
relative links, a SHA-256 inventory and a README. Original images remain embedded
in the existing PDF pages. The complete folder can be moved or zipped. A PDF
viewer with local-link support and compatible original video codecs is required;
web PDF viewers can restrict external file playback. No recompression is introduced.

Migration is additive and requires the controller to be stopped with no retained
camera/background host. A SQLite backup and copies of affected manifests are saved
under `runtime/production/backups/phase2-<unique timestamp>/` before applying:

```bash
runtime/environments/controller/bin/python deployment/migrate_session_reports.py
# After stopping the idle controller:
runtime/environments/controller/bin/python deployment/migrate_session_reports.py --apply
```

Five completed historical logical sessions were published with the new names.
The unfinished session stayed `WAITING_SOURCES`. All previous reports and media
were retained. The existing pending queue was preserved and debug mode restored.
See `PHASE2_VALIDATION.md` for measurements, samples and test limits.
