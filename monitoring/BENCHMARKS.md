# Local integration measurements

Two branch agents published four synthetic 640 × 360 feeds at 20 capture FPS on one Ubuntu workstation. Chromium displayed the feeds with the branch agent capped at 15 FPS. CPU is sampled process utilization as a percentage of one logical core. Memory is resident set size in MiB. Each browser measurement used a three-second sample after playback started.

| Phase | Capture FPS per camera | HQ displayed FPS per feed | Central CPU / RAM | Branch agent CPU / RAM |
|---|---:|---:|---:|---|
| Registration and capture, no viewers | 20 | — | 1.0% / 50.9 MiB | 1.0% / 96.0 MiB and 1.0% / 95.9 MiB |
| Single viewer | 20 | 14.7 | 1.0% / 50.9 MiB | 10.3% / 123.1 MiB and 1.0% / 95.9 MiB |
| Dual view | 20 | 14.7 each | 1.0% / 51.1 MiB | 8.2% / 123.6 MiB and 9.2% / 118.3 MiB |
| Four-camera grid | 20 | 14.7–15.0 | 1.0% / 51.1 MiB | 17.6% / 135.9 MiB and 18.9% / 131.9 MiB |
| Four-camera grid with one lossless recording | 20 | 14.7–15.0 | 0.7% / 51.1 MiB | 13.9% / 136.4 MiB and 26.5% / 171.5 MiB |

The recorded camera sustained 20 FPS. All 279 frames decoded at source resolution across five segments, with no recorded drops and matching presentation timestamps. The agent persisted 99 of those frames during a 4.95-second central outage. Recording continued after switching live monitoring off. A separate shared-camera regression verified pixel equality between a captured synthetic frame delivered over the local socket and a frame decoded from the lossless recording.

A real branch-side purity engine ran on a shared 640 × 360 synthetic source with the central service unavailable. Detection ran at 13.6–14.2 FPS after the initial sample, using 401.6–420.8% CPU and 659.6–740.1 MiB RSS. Disabling inference put the existing workflow into STOPPING while the branch recording remained active at 20 FPS with zero drops. The synthetic feed did not supply a real jewellery batch or a verified SOP outcome.

Validation also covered browser audio setup in both directions using synthetic microphone input, fullscreen, operator authorization and branch separation, central restart recovery, and HTTPS login and agent WSS registration through a local LAN interface. The production API and controller, readiness, tracking optimization, and shared-branch unit tests passed.

Run the same measurements on each target mini PC at the commissioned resolution. Physical capture devices and audio endpoints, actual jewellery SOP outcomes, serial hardware, and cross-machine Tailscale media were outside this workstation validation.
