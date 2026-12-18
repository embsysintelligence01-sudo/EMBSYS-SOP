#!/usr/bin/env python3
"""Offline, labelled simulation and optional real saved-frame comparison. No camera."""

import resource
import argparse, json, sys, time, resource
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "engines/Jeweltracker"),
    str(ROOT / "engines/Packetsealing_001"),
    str(ROOT),
]
import cv2
import numpy as np
from engines.purity.stone_geometry import StoneGeometryManager, configuration, rectangle
from engines.purity.box_trigger import StoneRecordingArea
from continuous_testing import StonePose

BOX = (80, 60, 220, 200)
SHAPE = (300, 400, 3)


def simulations(config):
    cases = {
        "clear_stone": [
            (i * 0.2, BOX, True, "NO_HAND_OBSERVED", True) for i in range(16)
        ],
        "gold_colour_rejected_by_old_HSV": [
            (i * 0.2, BOX, False, "NO_HAND_OBSERVED", True) for i in range(16)
        ],
        "corners_covered": [
            (i * 0.2, BOX, False, "OBSTRUCTED", False) for i in range(16)
        ],
        "complete_obstruction_with_calibration": [
            (i * 0.2, None, False, "OBSTRUCTED", False) for i in range(16)
        ],
        "glare_localization_only": [
            (i * 0.2, BOX, False, "UNKNOWN", False) for i in range(16)
        ],
        "bbox_fluctuation": [
            (
                i * 0.2,
                tuple(np.asarray(BOX) + (i % 3 - 1) * 8),
                True,
                "NO_HAND_OBSERVED",
                True,
            )
            for i in range(16)
        ],
        "slow_CPU_observations": [
            (i * 0.9, BOX, True, "NO_HAND_OBSERVED", True) for i in range(8)
        ],
        "temporary_model_failure": [
            (i * 0.2, BOX if i < 6 or i > 11 else None, True, "UNKNOWN", True)
            for i in range(16)
        ],
        "genuine_movement": [
            (
                i * 0.2,
                BOX if i < 8 else (220, 100, 360, 240),
                True,
                "NO_HAND_OBSERVED",
                True,
            )
            for i in range(16)
        ],
        "immediate_rubbing_with_calibration": [
            (i * 0.2, BOX, False, "OBSTRUCTED", False) for i in range(16)
        ],
        "single_false_localization": [
            (i * 0.2, BOX if i == 0 else None, False, "UNKNOWN", False)
            for i in range(16)
        ],
    }
    rows = []
    for name, observations in cases.items():
        manager = StoneGeometryManager(config)
        old = StoneRecordingArea()
        old_start = new_start = None
        old_available = new_available = 0
        calibration = (
            BOX
            if name
            in (
                "complete_obstruction_with_calibration",
                "immediate_rubbing_with_calibration",
            )
            else None
        )
        for ts, box, clear, obstruction, corners in observations:
            old_points = old.update(box if clear else None, ts, SHAPE, 25, False)
            obs = dict(
                timestamp=ts,
                bbox=box,
                confidence=0.9,
                quad=rectangle(box) if box is not None and corners else None,
                polygon=rectangle(box) if box is not None else None,
            )
            manager.observe(obs, ts, SHAPE, obstruction)
            grip = manager.grip(SHAPE, 25, calibration)
            if old_points:
                old_available += 1
                if old_start is None:
                    old_start = ts
            if grip["points"]:
                new_available += 1
                if new_start is None:
                    new_start = ts
        rows.append(
            dict(
                scenario=name,
                source="labelled synthetic localization observations",
                old_initialization_seconds=old_start,
                new_grip_available_seconds=new_start,
                old_grip_availability=old_available / len(observations),
                new_grip_availability=new_available / len(observations),
                revisions=manager.revision,
                precise_corners_available=manager.geometry is not None
                and manager.geometry["quad"] is not None,
                movement_recovery_seconds=(
                    next(
                        (
                            e["timestamp"] - 1.6
                            for e in manager.events
                            if e["event"] == "STONE_MOVED_CONFIRMED"
                        ),
                        None,
                    )
                    if name == "genuine_movement"
                    else None
                ),
            )
        )
    return rows


def video_frames(path, limit):
    """Decode a local video only; sample the first eight seconds at up to 5 FPS."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError("Recorded video could not be opened")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError("Recorded video has no valid frame rate")
    delivered = 0
    index = 0
    last = -1e9
    try:
        while delivered < limit and index / fps <= 8:
            ok, image = capture.read()
            if not ok:
                break
            timestamp = index / fps
            index += 1
            if timestamp - last < 0.2 - 0.001:
                continue
            last = timestamp
            delivered += 1
            yield timestamp, image
    finally:
        capture.release()


def saved_frames(session, limit):
    import jewel_tracker_5 as tracker
    from engines.purity.baseline_hands import BaselineHandChecks

    if session.is_file():
        frames = video_frames(session, limit)
    else:
        metadata = session / "frames.jsonl"
        entries = [
            json.loads(line)
            for line in metadata.read_text().splitlines()
            if line.strip()
        ]
        available = [entry for entry in entries if (session / entry["file"]).is_file()]
        indices = np.unique(
            np.linspace(0, len(available) - 1, min(limit, len(available)), dtype=int)
        )
        frames = (
            (
                available[index]["timestamp"],
                cv2.imread(str(session / available[index]["file"])),
            )
            for index in indices
        )
    watcher = tracker.StoneWatcher(
        None, tracker.StoneOnnxModel(tracker.STONE_MODEL_PATH), lambda: None
    )
    manager = StoneGeometryManager()
    old_pose = StonePose()
    old_area = StoneRecordingArea()
    checks = BaselineHandChecks()
    rows = []
    old_start = new_start = None
    origin = None
    try:
        for ts, frame in frames:
            if frame is None:
                continue
            origin = ts if origin is None else origin
            started = time.perf_counter()
            box = watcher.model_box(frame)
            inference = time.perf_counter() - started
            observation = dict(watcher.model_observation or {}, timestamp=ts, bbox=box)
            clear = old_pose.update(frame, ts, box)
            old_points = old_area.update(
                box if clear else None, ts, frame.shape, 25, False
            )
            hand_state = "UNKNOWN"
            if box is not None:
                future = checks.request(frame, rectangle(box), ts)
                value = future.result(timeout=10) if future is not None else {}
                if value.get("status") in ("OBSERVED", "NO_HAND_OBSERVED"):
                    hand_state = (
                        "OBSTRUCTED" if value["mask"].mean() > 0.08 else value["status"]
                    )
            manager.observe(observation, ts + inference, frame.shape, hand_state)
            grip = manager.grip(frame.shape, 25)
            if old_points and old_start is None:
                old_start = ts - origin
            if grip["points"] and new_start is None:
                new_start = ts - origin
            rows.append(
                dict(
                    timestamp=ts,
                    detected=box is not None,
                    old_clear=clear,
                    hand_state=hand_state,
                    old_grip=bool(old_points),
                    new_grip=bool(grip["points"]),
                    provisional=grip["provisional"],
                    model_seconds=inference,
                )
            )
    finally:
        checks.close()
    return dict(
        source=(
            "local recorded video fragment"
            if session.is_file()
            else "real retained camera frames, not a fresh physical acceptance session"
        ),
        frames=len(rows),
        old_initialization_seconds=old_start,
        new_grip_available_seconds=new_start,
        old_grip_availability=sum(row["old_grip"] for row in rows) / max(1, len(rows)),
        new_grip_availability=sum(row["new_grip"] for row in rows) / max(1, len(rows)),
        mean_model_seconds=sum(row["model_seconds"] for row in rows)
        / max(1, len(rows)),
        limitation="Subset of retained frames; no independently labelled rubbing/grip or chemical application times. Not a false-trigger or baseline-recovery rate.",
        observations=rows,
    )


def evidence_controls():
    from concurrent.futures import Future
    from types import SimpleNamespace
    from acid_application import AcidApplicationVerifier
    from acid_freshness import normalized
    from engines.purity.baseline_hands import BaselineHandChecks
    from engines.purity.box_trigger import BoxRecordingTrigger

    def image(acid=False):
        frame = np.full(SHAPE, 230, np.uint8)
        frame[60:200, 80:220] = 65
        if acid:
            frame[107:139, 128:143] = 10
        return frame

    baseline_rows = []
    quad = rectangle(BOX)
    for name, baseline_ts, alternatives in (
        ("obstructed_baseline_with_real_earlier_frame", 8, [7.5]),
        ("late_baseline_with_real_earlier_frame", 11, [7.5]),
        ("no_usable_earlier_frame", 8, []),
        ("only_post_candidate_frame", 8, [10.1]),
    ):
        futures = {}
        for timestamp in [baseline_ts] + alternatives:
            job = Future()
            job.set_result(
                dict(
                    status="OBSERVED" if timestamp == 8 else "NO_HAND_OBSERVED",
                    mask=(
                        np.ones((256, 256), bool)
                        if timestamp == 8
                        else np.zeros((256, 256), bool)
                    ),
                )
            )
            futures[timestamp] = job
        verifier = AcidApplicationVerifier(
            normalized(image(), quad),
            np.zeros((256, 256), np.uint8),
            baseline_timestamp=baseline_ts,
            baseline_alternatives=[
                dict(timestamp=ts, image=normalized(image(), quad))
                for ts in alternatives
            ],
            baseline_hand_check=lambda support, ts: BaselineHandChecks.reason(
                futures.get(ts), support
            ),
        )
        wet = image(True)
        verifier.offer(wet, quad, dict(bbox=(125, 100, 148, 145), confidence=0.94), 10)
        verifier.observe(wet, quad, 10)
        result = verifier.observe(wet, quad, 10.04)
        baseline_rows.append(
            dict(
                scenario=name,
                expected_recovery=name.startswith(("obstructed", "late_")),
                recovered=result is not None,
            )
        )
    frame = np.full((100, 160, 3), 235, np.uint8)
    gold = SimpleNamespace(
        c=np.array([110, 52]),
        mask=np.ones((10, 10), np.uint8),
        origin=(105, 47),
        box=(105, 47, 115, 57),
    )
    trigger_rows = []
    for name, kind, has_gold, expected in (
        ("grip_and_jewellery", "pinch", True, 1),
        ("hand_without_jewellery", "pinch", False, 0),
        ("jewellery_without_hand", "none", True, 0),
        ("open_hand_with_jewellery", "open", True, 0),
        ("grip_outside_working_zone", "outside", True, 0),
    ):
        points = np.full((21, 2), (110.0, 52.0), np.float32)
        points[4] = (100, 52)
        points[8] = (120, 52)
        if kind == "open":
            points[4] = (60, 52)
            points[8] = (145, 52)
        if kind == "outside":
            points[:] = (20, 20)
        hands = (
            []
            if kind == "none"
            else [SimpleNamespace(points=points, handedness="Right", scale=40)]
        )
        model = SimpleNamespace(detect=lambda *a, **k: hands, close=lambda: None)
        trigger = BoxRecordingTrigger(lambda: model)
        count = 0
        settings = dict(
            points=((0.5, 0.3), (0.9, 0.8)),
            pinch_px=40,
            gold_fallback=False,
            allow_provisional_without_identity=True,
        )
        try:
            for ts in (1, 1.2, 1.4, 1.6, 1.8, 2):
                if trigger.observe(
                    (0, "persistent"),
                    frame,
                    ts,
                    [],
                    [gold] if has_gold else [],
                    settings,
                ):
                    count += 1
        finally:
            trigger.close()
        trigger_rows.append(
            dict(scenario=name, expected_events=expected, observed_events=count)
        )
    return dict(
        source="labelled synthetic controls; not physical rates",
        baseline_cases=baseline_rows,
        baseline_recovery_rate=sum(
            row["recovered"] for row in baseline_rows if row["expected_recovery"]
        )
        / 2,
        false_baseline_recoveries=sum(
            row["recovered"] for row in baseline_rows if not row["expected_recovery"]
        ),
        trigger_cases=trigger_rows,
        false_trigger_rate=sum(
            row["observed_events"]
            for row in trigger_rows
            if row["expected_events"] == 0
        )
        / 4,
        missed_trigger_rate=sum(
            row["observed_events"] == 0
            for row in trigger_rows
            if row["expected_events"] == 1
        ),
        duplicate_events=sum(
            max(0, row["observed_events"] - row["expected_events"])
            for row in trigger_rows
            if row["expected_events"]
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session",
        type=Path,
        help="Saved frame session directory or local recorded video file",
    )
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/stone-initialization-validation.json",
    )
    args = parser.parse_args()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    config = configuration()
    results = dict(
        config=config, simulation=simulations(config), physical_acceptance="PENDING"
    )
    grid = []
    for required in (2, 3, 4):
        for tolerance in (0.04, 0.08, 0.12):
            for iou in (0.55, 0.65, 0.75):
                selected = dict(
                    config,
                    required_observations=required,
                    relative_center_tolerance=tolerance,
                    minimum_iou=iou,
                )
                rows = simulations(selected)
                grid.append(
                    dict(
                        required=required,
                        relative_tolerance=tolerance,
                        iou=iou,
                        scenarios_with_grip=sum(
                            row["new_grip_availability"] > 0 for row in rows
                        ),
                        false_localization_available=next(
                            row["new_grip_availability"]
                            for row in rows
                            if row["scenario"] == "single_false_localization"
                        ),
                    )
                )
    results["parameter_grid"] = grid
    results["evidence_controls"] = evidence_controls()
    controls = results["evidence_controls"]
    if (
        controls["false_baseline_recoveries"]
        or controls["baseline_recovery_rate"] != 1
        or any(
            row["expected_events"] != row["observed_events"]
            for row in controls["trigger_cases"]
        )
    ):
        raise RuntimeError("Stone recording or baseline controls failed")
    if args.session:
        results["saved_frames"] = saved_frames(args.session, args.frames)
    results["unmeasured"] = dict(
        physical_false_trigger_rate="Needs independently labelled actions",
        physical_missed_trigger_rate="Needs independently labelled actions",
        physical_baseline_recovery_rate="Needs confirmed pre-application visibility labels",
    )
    results["resources"] = dict(
        wall_seconds=time.perf_counter() - wall_start,
        cpu_seconds=time.process_time() - cpu_start,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in results.items()
                if k not in ("parameter_grid", "simulation", "saved_frames")
            }
        )
    )
    for row in results["simulation"]:
        print(
            row["scenario"],
            row["old_initialization_seconds"],
            row["new_grip_available_seconds"],
        )
    if "saved_frames" in results:
        print({k: v for k, v in results["saved_frames"].items() if k != "observations"})
    print("Report:", args.output)


if __name__ == "__main__":
    main()
