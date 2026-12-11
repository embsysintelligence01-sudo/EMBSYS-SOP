# Purity camera resolution experiment

Select **2K**, **Full HD**, or **HD** in the USB camera controls before connecting. The USB driver receives a request for 2560 × 1440, 1920 × 1080, or 1280 × 720 respectively. The first delivered frame determines the actual resolution shown in Events and saved in `camera_source.json`. The recorder and models receive that frame at its delivered size. RTSP uses the size supplied by the configured camera stream.

Saved bench, stone, and test zones use the 2560 × 1440 coordinate grid. The worker maps those points to the delivered frame. The experiment scales camera-space distances and areas for the known modes, including pinch distance, jewellery matching, mask-area checks, and rubbing motion. Model input dimensions and existing confidence and reaction rules are used in all modes. The zone mapping assumes the camera keeps the same field of view. If a native mode changes the sensor crop, redraw the zones in that mode.

## Headless production

```bash
./run.sh --headless-purity --camera 0 --resolution 1920x1080
```

Omit the camera and resolution options to use the saved connection. `--output` changes the evidence root and `--duration` ends and finalizes a timed run. Ctrl+C also finalizes the session. The mode uses the existing production worker and skips live visual overlays and GUI tables. It retains evidence recordings, model inference and finalization. Each session writes `camera_performance.jsonl` with measured gold and acid latency, live gold and recorder FPS, CPU use, RSS, swap counters and recorder backlog.

## Paired replay results

The experiment used the five assigned or provisionally assigned jewel activities in session `20261210_105247_388b7f1a`. Every mode used the same source samples. Some stages have only compacted 720p evidence, so those samples cannot measure detail the original camera might have resolved at 2K. The run re-used the recorded stone geometry and measured model components offline. It did not measure live camera throughput or end-to-end verification accuracy.

| Metric | 2K | Full HD | HD |
| --- | ---: | ---: | ---: |
| Gold inference and filtering throughput, frames/s | 8.12 | 15.95 | 16.94 |
| Gold latency, ms | 123.2 | 62.7 | 59.0 |
| Stone model latency, ms | 172.2 | 184.2 | 174.0 |
| Rubbed-mark model latency, ms | 60.9 | 64.7 | 60.8 |
| Acid model latency, ms | 87.3 | 77.6 | 76.1 |
| Reaction classifier latency, ms | 15.4 | 14.4 | 12.4 |
| Process CPU during replay, % of one core | 145.6 | 169.5 | 172.4 |
| Peak process RSS, MiB | 1,284 | 1,268 | 1,264 |
| Process swap at end, MiB | 0 | 0 | 0 |
| System swap pages in / out during replay | 77 / 6,651 | 1,214 / 4,528 | 165 / 2,338 |
| JPEG size for the four original 2K bench frames, KiB | 475.7 | 383.8 | 202.6 |
| JPEG PSNR against those same originals, dB | 61.3 | 41.6 | 38.1 |
| Smallest bench detections matching the 2K reference at IoU ≥ 0.5 | 20/20 | 20/20 | 20/20 |
| Rubbed-mark boxes detected across ten samples | 4 | 4 | 4 |
| Acid boxes detected across 15 samples | 7 | 7 | 6 |
| Reaction labels agreeing with the saved results | 5/5 | 5/5 | 4/5 |

JPEG measurements used the recorder’s quality-95 setting. Source detail and prior archive compression affect model agreement. All five archived results were non-gold. HD missed one acid detection and returned `invalid` for J2 in the component test. System swap counts include every process on the host. CPU utilization in this replay mixed decoding, image resizing, recording work and inference.

**Full HD is the lowest mode that matched the sampled 2K outcomes.** It is the candidate for native camera validation. The application defaults to 2K. The native acceptance run needs the same five physical jewels, including small pieces, and compares camera telemetry and finalized manifests at each delivered resolution. A USB camera was unavailable in this workspace.

To rerun the paired replay from the repository root:

```bash
for mode in 2560x1440 1920x1080 1280x720; do
  runtime/environments/purity/bin/python development/benchmark_purity_resolution.py \
    --session engines/Jeweltracker/captures/sessions/20261210_105247_388b7f1a \
    --resolution "$mode" --output "/tmp/purity-resolution-$mode.json"
done
```
