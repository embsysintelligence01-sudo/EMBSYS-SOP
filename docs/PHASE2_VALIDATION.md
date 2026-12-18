# Phase 2 validation

Tests run on this Ubuntu mini PC on 28 November 2026. No AI model, threshold,
tracking or evidence-verification algorithm was replaced. Raw logs and customer
samples remain local under ignored `outputs/phase2/` and `runtime/validation/`.

## Results

| Check | Result |
|---|---|
| Baseline publication tests before modification | 2 passed |
| Original purity regression | 519 passed |
| Original sealing regression | 356 passed |
| Original release regression | 94 run; passed, 1 pre-existing skip |
| Controller/API regression | 23 passed |
| Desktop integration | 50 run; passed, 2 environment-specific skips |
| Shared identity/camera handoff | 4 passed |
| Production sealing export without purity copy | 1 passed |
| Session publication, retries, restart, reset, portable export and status provenance | 16 passed |
| Real workers: purity-only, standalone sealing, linked pledge, release | Passed on recorded input |
| Native RESET and deliberate engine crash recovery | Passed in isolated replay |
| Debug viewer closure during linked acquisition | Passed |
| API crash/restart, browser/panel closure, duplicate START | Passed |
| Source/model integrity | Passed; 12 explicitly reviewed lifecycle/publication changes against original baseline |
| Clean tracked checkout with separately provisioned assets | Purity, sealing, release, controller and nine restored evidence modules imported successfully |
| Merged detailed jewel page | Pixel-identical render to the original page |
| Relocated evidence package | Relative links resolved after moving the folder |
| Actual Ubuntu PDF-button playback | Evince opened the acid clip in Totem; Playing status and advancing playback position observed |

The standalone sealing replay now uses an existing positive-jewel fixture and
waits long enough to establish the source engine's batch. An empty-bed/startup-only
STOP is explicitly a missing-source case, not a successful report publication.
The acceptance harness now waits for the durable publication status before checking
the final manifest, rather than racing background publication after engine STOP.
No detector threshold or production camera resolution was changed for this test.

## Counts and storage

A successful phase-1 linked replay kept 8 PDFs / 14 pages / approximately 34.4 KB:
two activity finals, three publication copies and an additional copied purity PDF
inside sealing. A phase-2 linked replay kept 3 PDFs / 7 pages / approximately
17.3 KB: the two existing source PDFs and one authoritative pledge final. No copied
purity PDF was generated in sealing. These are small recorded fixtures, not a
general compression benchmark; actual sizes depend on the original evidence.

Historical migration intentionally increases current total storage because old
reports are retained and new finals include all detailed jewel evidence. It does
not claim to recover historical disk space. Image/video storage and existing
retention policies are unchanged. The pre-migration production inventory was
25 PDFs / 44 pages / 535,348 bytes. Before/after inventories and final merge timings
are recorded in `outputs/phase2/`; source counts and file sizes are checked there.
Publication timing is recorded per session in `session-report.json` and the ledger.
After additive migration and preservation of superseded summary versions, the
production inventory was 35 PDFs / 84 pages / 1,341,485 bytes. All 79 pre-existing
image/video files still existed with their original sizes. Final publication took
0.022–0.165 seconds across the five migrated sessions.

Five fixture runs compared the previous branch's copy/merge publication with the
new session merger using the same existing source PDFs. Median publication time
was 0.0278 seconds before and 0.0269 seconds after: effectively similar at this
scale. The useful change is fewer duplicate outputs and durable background
publication, not a claimed inference/analysis speedup. Original engine report
rendering and model analysis were excluded from this timing comparison.

## Local sample artifacts

- Actual retained-jewel example: its session-level `reports/Purity_Report.pdf`.
  It includes the original overview and detailed rubbing/acid evidence pages.
- Actual same-session historical merge: its session-level `reports/Pledge_Report.pdf`.
- Recorded-input samples: the final report paths in
  `outputs/phase2/sample-reports.json` for pledge, sealing and releasing.
- Relocated package: `outputs/phase2/samples/`; open its named final PDF with its
  `evidence/` directory alongside it. Samples are not committed to Git.

Source PDF designs were inspected before editing. Common summaries and merged
evidence pages were rendered with Poppler and visually inspected. Content-stream
and page-geometry preservation are also asserted in unit tests. Full-jewel report
buttons jump internally when their evidence pages are included. Existing video
buttons retain their rectangles, labels and styling.

## Limits

Playback was tested on this PC with Evince and Totem, including a package moved to
another local folder. It was not physically transferred to another computer;
another machine needs a compatible PDF viewer and the original media codecs.
The existing physical-camera, monitor hot-unplug, true power-loss/reboot and serial
hardware commissioning tests remain pending. Evidence jobs lost with an actual
native process crash retain their existing recovery/review limitations; merging
does not manufacture missing analysis. LAN access and the queue-only frontend
remain unchanged. No remote push or customer-data upload was performed.
