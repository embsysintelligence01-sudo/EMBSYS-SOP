# Simplified Hand Entry Trigger

The configuration and replay below describe the earlier implementation. See the [identity regression investigation](PURITY_IDENTITY_REGRESSION.md) for the revised ownership rules, overlay timing and replay results.

Choose **Experimental Features → Recording trigger → Simplified Hand Entry Trigger** before connecting the standalone purity app. The headless runner accepts `--trigger-mode 'Simplified Hand Entry Trigger'`. The production controller accepts the same value in `EMBSYS_PURITY_TRIGGER_MODE`. Current Logic is the default in all three entry points.

Gold processing runs throughout acquisition. The live preview holds the last valid mask for up to 250 ms. Hand observations use the existing landmarks independently of gold. An entry pins footage immediately, and either side can enter while the other supports the stone. During an open activity, additional entries share its footage unless live evidence establishes a different jewel. An independently confirmed reaction can finish its existing capture window after the next activity starts. Identity can be attached to the same activity using fresh masks, the existing appearance gallery, or corroborated original-position and return evidence. Unresolved activities remain `UNASSIGNED` and require review.

## Replay comparison

Both modes ran the headless worker on the same 99 seconds of 1280 × 720 bench footage at 12 source FPS. The input used seconds 0–52 and 124–171 from the frame journal of session `20261215_120010_b0b17cdb`. Visual review identified two trips to the stone by the same round pendant, J2, at roughly 24 and 87 seconds into the replay. The support hand also entered without carrying jewellery. Processing averages use 15 five-second samples ending between replay seconds 20 and 95. CPU is process CPU, where 100% corresponds to one fully used core.

| Measure | Current Logic | Simplified Hand Entry Trigger |
| --- | --- | --- |
| First provisional capture | About 4.0 s | About 1.6 s, before IDs locked |
| Missed pickups in recorded footage | 0 of 2 | 0 of 2 |
| Incorrect confirmed assignments | 2, a support-only J4 interval and the second J2 visit assigned to J3 | 0 observed |
| Duplicate jewellery activity records | 1 split of the same J2 workflow, plus the support-only record | 0 observed |
| Exported activity records | 3, plus 1 unassigned review clip | 1, linked to J2 at about 25.5 s |
| Jewels registered at setup | 4 | 4 |
| Gold inference FPS | 7.77 | 9.20 |
| Recording FPS | 11.97 | 11.99 |
| Process CPU | 499.6% of one core | 511.5% of one core |

The experimental archive decoded through the end of the 99-second input and included both visits in the J2 clip. This replay contains one visually identifiable jewellery workflow and no confirmed acid reaction. Tests exercise independent hand entries, brief dropouts, stale masks, ambiguous IDs, return-based identity, and capture of a previous reaction through its deadline after handoff. Physical-camera FPS, acid-application and wiping duplicate rates, and the error rate across different jewels remain unmeasured.
