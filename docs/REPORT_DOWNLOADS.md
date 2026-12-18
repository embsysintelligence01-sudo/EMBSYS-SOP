# Reports in the activity queue

The ordered activities table has separate **Action** and **Report** columns.
Remove remains available only for eligible, never-started activities.

After an activity finishes, Report shows **Preparing report…** until its session
publication completes. It then offers **Download PDF** and **Evidence package**.
Failed or missing publications show **Report unavailable**. Pending activities
show a dash. Workflow completion and report availability do not verify missing
SOP evidence.

Linked purity and sealing rows refer to the same **Pledge_Report.pdf**, available
only after both reports finalize. Standalone workflows retain **Purity_Report.pdf**,
**Sealing_Report.pdf**, and **Release_Report.pdf**. Filenames downloaded through the
browser include the Loan ID. Existing PDF designs and source evidence are unchanged.

The PDF download preserves the exact final publication bytes. For video playback
on another computer, download the evidence ZIP, extract it fully, and open the
PDF inside that folder. Keep its evidence folder beside it. The existing exporter
rewrites relative links and includes only explicitly linked evidence, an inventory,
and playback instructions. A supported PDF viewer and original video codecs are
still needed; browser PDF viewers may not launch local videos.

Downloads use the browser tab's configured authentication header, never a token
in a URL. Only registered, finalized session reports are served. File paths and
engine predictions are excluded from the browser queue response. A reset or new
attempt hides an older publication until the replacement finalizes; historical
reports remain on disk.

Evidence ZIP creation runs in a backend request worker, with one package build
at a time. It does not start an engine or acquire a camera. Requests during a
build can retry when notified. Completed ZIPs are atomically cached under
`runtime/production/downloads/<hashed session ID>/<report SHA256>.zip`; only
obsolete generated ZIP caches for that session are removed after a successful
replacement. Authoritative evidence and report locations remain unchanged.
ZIP delivery caches use extra storage and may be removed while downloads are
idle; they are rebuilt on demand. Large ZIPs take time to download.

Validation:

```bash
runtime/environments/controller/bin/python deployment/validate.py --checks controller-api,report-downloads,publication-jobs,source-model-integrity
node --check frontend/app.js
node tests/report_frontend.js
```

Download tests exercise all final names, linked-session waiting, missing/failed
publication, reset attempts, authentication, cross-origin rejection, path escapes,
atomic failure cleanup, bounded packaging, cache reuse, and portable video links.
Media in unit tests is synthetic; these tests do not claim physical camera or
viewer playback validation.

On 30 November 2026, targeted regression checks passed: 8 download tests,
23 controller/API tests, 16 publication tests, and source/model integrity.
The Node browser-behavior check passed. A read-only smoke test against the
reloaded debug backend downloaded an existing 377,785-byte PDF and 5,374,620-byte
ZIP (7 files); all 8 local PDF links resolved after extraction to another folder.
No customer loan records were created or changed by the smoke test. Actual
external-player launch was not repeated in this change.
