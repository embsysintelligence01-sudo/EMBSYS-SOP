# Stone overlay freeze correction — 1 December 2026

The standalone purity log records the same processing-worker exception at
15:04:06 and 15:06:10 IST. `Worker.draw` passed median-filtered floating-point
stone bounds to OpenCV's integer-only `rectangle` API. The exception terminated
processing while the window retained its last displayed frame. An available grip
region and a ready hand model on that frozen frame did not establish continued
inference. This was a rendering regression introduced by the persistent geometry
integration, rather than an acid-baseline or stone-visibility gate.

The renderer now rounds coordinates only at the drawing boundary, for both the
rectangle and its text label. Geometry and verification retain subpixel precision.
The regression test constructs the actual Qt worker without starting it, supplies
subpixel geometry and executes the real OpenCV overlay path without a camera.

Review also found placement padding operated on a NumPy view of persistent bounds.
Padding now uses an explicit copy; a separate regression checks that repeated
placement updates cannot expand the authoritative stone geometry. This prevents
rendering/placement instructions from changing localization and grip bounds.

The logs also contain historical archive cleanup warnings (a missing optional
image decoder and failed FFmpeg archive encoding). Those warnings retain source
evidence and are separate from the traceback that stopped inference. This patch
does not claim to repair the archive encoder.

The focused geometry suite passes 23 tests, including the two new regressions.
The full purity suite passes 556 tests; the deployment validation report records
the purity, source integrity, diagnostics and linked handoff reruns.
No detector, threshold, ownership, baseline verification or PDF design is changed.
Reopen an independent application to load the fix; controller-managed activities
load it with their next engine process. A crashed process cannot resume inference
through an in-window recording reset.
