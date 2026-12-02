"""Persistent model localization; recording availability is not surface verification."""

from collections import deque
from pathlib import Path
import json
import cv2
import numpy as np


def configuration():
    return json.loads(
        (
            Path(__file__).resolve().parents[2] / "configs/stone_geometry.json"
        ).read_text()
    )


def box_iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    intersection = np.prod(
        np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    )
    return float(
        intersection
        / max(1.0, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection)
    )


def rectangle(box):
    x1, y1, x2, y2 = box
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def segmentation_geometry(mask, bbox):
    """Derive corners only from the existing segmentation, never a colour mask."""
    if mask is None:
        return None, None
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    polygon = (
        cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        .reshape(-1, 2)
        .astype(np.float32)
    )
    quad = None
    area = max(1.0, np.prod(np.asarray(bbox[2:]) - np.asarray(bbox[:2])))
    if (
        len(polygon) == 4
        and cv2.isContourConvex(polygon)
        and 0.65 <= cv2.contourArea(polygon) / area <= 1.45
    ):
        centre = polygon.mean(axis=0)
        quad = polygon[
            np.argsort(np.arctan2(polygon[:, 1] - centre[1], polygon[:, 0] - centre[0]))
        ]
        quad = np.roll(quad, -np.argmin(quad.sum(axis=1)), axis=0)
    return quad, polygon


class StoneGeometryManager:
    def __init__(self, config=None):
        self.config = configuration() if config is None else dict(config)
        self.samples = deque(maxlen=self.config["window_observations"])
        self.geometry = None
        self.revision = 0
        self.shape = None
        self.last_source = -float("inf")
        self.anchor = None
        self.reason = "STONE_NOT_LOCALIZED"
        self.events = deque(maxlen=100)
        self.alignment_revision = None
        self.current_reliable = False
        self.first_observation_at = None
        self.initialized_at = None
        self.metrics = dict(
            fresh_observations=0,
            repeated_observations=0,
            stale_observations=0,
            confirmed_movements=0,
        )

    def compatible(self, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        scale = max(1.0, np.linalg.norm((a[2:] - a[:2] + b[2:] - b[:2]) / 2))
        shift = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2) / scale
        areas = np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2])
        return (
            box_iou(a, b) >= self.config["minimum_iou"]
            and shift <= self.config["relative_center_tolerance"]
            and min(areas) / max(areas) >= self.config["minimum_area_ratio"]
        )

    def observe(
        self, observation, now, shape, obstruction="UNKNOWN", alignment_revision=None
    ):
        shape = tuple(shape[:2])
        if self.shape is not None and (
            self.shape != shape or alignment_revision != self.alignment_revision
        ):
            self.geometry = None
            self.anchor = None
            self.samples.clear()
            self.revision += 1
            self.last_source = max(self.last_source, float(now))
            self.current_reliable = False
            self.events.append(
                dict(
                    timestamp=now,
                    event="CAMERA_ALIGNMENT_INVALIDATED",
                    revision=self.revision,
                )
            )
        self.shape = shape
        self.alignment_revision = alignment_revision
        self.samples = deque(
            (
                s
                for s in self.samples
                if now - s["timestamp"] <= self.config["window_seconds"]
            ),
            maxlen=self.config["window_observations"],
        )
        if observation is None:
            self.current_reliable = False
            self.reason = (
                "DETECTION_MISSING_GEOMETRY_RETAINED"
                if self.geometry
                else "STONE_NOT_LOCALIZED"
            )
            return False
        ts = float(observation["timestamp"])
        if now - ts > self.config["max_source_age_seconds"]:
            self.current_reliable = False
        if ts <= self.last_source:
            self.metrics["repeated_observations"] += 1
            self.reason = "REPEATED_OR_OUT_OF_ORDER_OBSERVATION"
            return False
        self.last_source = ts
        if not 0 <= now - ts <= self.config["max_source_age_seconds"]:
            self.metrics["stale_observations"] += 1
            self.current_reliable = False
            self.reason = "STALE_OBSERVATION_NOT_COUNTED"
            return False
        self.samples = deque(
            (
                s
                for s in self.samples
                if now - s["timestamp"] <= self.config["window_seconds"]
            ),
            maxlen=self.config["window_observations"],
        )
        box = observation.get("bbox")
        if (
            box is None
            or observation.get("confidence", 0) < self.config["minimum_confidence"]
        ):
            self.current_reliable = False
            self.samples.append(dict(timestamp=ts, bbox=None))
            self.reason = (
                "SURFACE_OBSTRUCTED_GEOMETRY_RETAINED"
                if obstruction == "OBSTRUCTED"
                else "DETECTION_MISSED"
            )
            return False
        box = np.asarray(box, float)
        h, w = shape
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or np.any(box[:2] < 0)
            or box[2] > w
            or box[3] > h
            or np.any(box[2:] - box[:2] < 4)
        ):
            self.reason = "INVALID_DETECTOR_BOUNDS"
            return False
        if (
            obstruction == "OBSTRUCTED"
            and self.geometry is not None
            and not self.compatible(self.anchor, box)
        ):
            self.current_reliable = False
            self.reason = "SURFACE_OBSTRUCTED_GEOMETRY_RETAINED"
            return False  # A partial hand-covered box cannot prove relocation.
        sample = dict(observation, bbox=box.copy())
        if obstruction == "OBSTRUCTED":
            sample["quad"] = None
        self.metrics["fresh_observations"] += 1
        if self.first_observation_at is None:
            self.first_observation_at = ts
        self.samples.append(sample)
        valid = [s for s in self.samples if s["bbox"] is not None]
        clusters = [
            [s for s in valid if self.compatible(s["bbox"], seed["bbox"])]
            for seed in valid
        ]
        group = (
            max(clusters, key=lambda g: (len(g), max(s["timestamp"] for s in g)))
            if clusters
            else []
        )
        if len(group) < self.config["required_observations"]:
            self.current_reliable = False
            self.reason = "ROLLING_LOCALIZATION_PENDING"
            return False
        bounds = np.median([s["bbox"] for s in group], axis=0)
        moved = self.geometry is not None and not self.compatible(self.anchor, bounds)
        previous = self.geometry
        previous_precise = previous is not None and previous.get("quad") is not None
        quads = [
            np.asarray(s["quad"], np.float32)
            for s in group
            if s.get("quad") is not None
        ]
        quad = (
            np.median(quads, axis=0).astype(np.float32)
            if len(quads) >= self.config["required_observations"]
            else None
        )
        if moved and previous_precise:
            # A truncated/extended box under a hand cannot prove relocation.
            # Require a new segmentation consensus with a comparable stone shape.
            old_quad = np.asarray(previous['quad'],np.float32)
            old_bounds = np.r_[old_quad.min(axis=0),old_quad.max(axis=0)]
            new_bounds = None if quad is None else np.r_[quad.min(axis=0),quad.max(axis=0)]
            comparable = False
            if quad is not None:
                old_edges=np.sort(np.linalg.norm(np.roll(old_quad,-1,axis=0)-old_quad,axis=1))
                new_edges=np.sort(np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1))
                ratios=np.minimum(old_edges,new_edges)/np.maximum(1.,np.maximum(old_edges,new_edges))
                comparable=bool(np.all(ratios>=1-self.config.get('relocation_shape_tolerance',.15)))
            if quad is None or not comparable or self.compatible(old_bounds,new_bounds):
                self.current_reliable=False
                self.reason='RELOCATION_UNCONFIRMED_GEOMETRY_RETAINED'
                return False
        if self.geometry is None or moved:
            self.revision += 1
            self.anchor = bounds.copy()
        quad_timestamp = (
            max(
                (s["timestamp"] for s in group if s.get("quad") is not None),
                default=None,
            )
            if quad is not None
            else None
        )
        if quad is None and previous is not None and not moved:
            quad = previous.get("quad")
            quad_timestamp = previous.get("quad_timestamp")
        latest = max(group, key=lambda s: s["timestamp"])
        self.geometry = dict(
            bbox=bounds,
            quad=quad,
            polygon=latest.get("polygon"),
            quad_timestamp=quad_timestamp,
            segmentation_available=latest.get("segmentation_available", False),
            timestamp=latest["timestamp"],
            confidence=float(np.median([s["confidence"] for s in group])),
            revision=self.revision,
            source="EXISTING_STONE_MODEL",
            observations=len(group),
            source_timestamps=[s["timestamp"] for s in group],
            corner_source_timestamps=(
                [s["timestamp"] for s in group if s.get("quad") is not None]
                if len(quads) >= self.config["required_observations"]
                else (
                    previous.get("corner_source_timestamps", [])
                    if previous is not None and quad is not None
                    else []
                )
            ),
        )
        relocation = moved and previous_precise
        self.reason = (
            "STONE_MOVED_CONFIRMED"
            if relocation
            else "LOCALIZATION_REFINED" if moved else "LOCALIZATION_AVAILABLE"
        )
        self.current_reliable = self.compatible(box, bounds)
        if self.initialized_at is None:
            self.initialized_at = now
        if moved:
            if relocation:
                self.metrics["confirmed_movements"] += 1
            self.events.append(
                dict(
                    timestamp=now,
                    event=(
                        "STONE_MOVED_CONFIRMED"
                        if relocation
                        else "LOCALIZATION_REFINED"
                    ),
                    revision=self.revision,
                    bbox=bounds.tolist(),
                )
            )
        return relocation

    def grip(self, shape, margin_percent, calibrated_zone=None):
        h, w = shape[:2]
        if self.geometry is not None:
            box = self.geometry["bbox"]
            source = "VALIDATED_LOCALIZATION"
            provisional = self.geometry["quad"] is None
            if not self.current_reliable:
                source = "RETAINED_GEOMETRY"
                provisional = True
        elif calibrated_zone is not None:
            zone = np.asarray(calibrated_zone, float)
            if zone.shape == (4,):
                box = zone
            elif zone.ndim == 2 and zone.shape[1] == 2:
                box = np.r_[zone.min(axis=0), zone.max(axis=0)]
            else:
                return dict(
                    points=(),
                    source="UNAVAILABLE",
                    provisional=True,
                    revision=self.revision,
                )
            if (
                not np.isfinite(box).all()
                or np.any(box[:2] < 0)
                or box[2] > w
                or box[3] > h
                or np.any(box[2:] - box[:2] < 4)
            ):
                return dict(
                    points=(),
                    source="INVALID_CALIBRATION",
                    provisional=True,
                    revision=self.revision,
                )
            source = "CALIBRATED_WORKING_ZONE"
            provisional = True
        else:
            return dict(
                points=(),
                source="UNAVAILABLE",
                provisional=True,
                revision=self.revision,
            )
        x1, y1, x2, y2 = box
        dx, dy = (x2 - x1) * margin_percent / 100, (y2 - y1) * margin_percent / 100
        bounds = (
            max(0.0, x1 - dx),
            max(0.0, y1 - dy),
            min(w - 1.0, x2 + dx),
            min(h - 1.0, y2 + dy),
        )
        return dict(
            points=(
                (bounds[0] / (w - 1), bounds[1] / (h - 1)),
                (bounds[2] / (w - 1), bounds[3] / (h - 1)),
            ),
            bbox=list(map(float, box)),
            source=source,
            provisional=provisional,
            revision=self.revision,
        )

    def snapshot(self, now):
        info = dict(
            reason=self.reason,
            revision=self.revision,
            rolling_observations=len(self.samples),
            localization="AVAILABLE" if self.geometry is not None else "PENDING",
            geometry="UNVERIFIED",
            source_age_seconds=None,
            camera_shape=list(self.shape) if self.shape is not None else None,
        )
        info["metrics"] = dict(
            self.metrics,
            initialization_seconds=(
                self.initialized_at - self.first_observation_at
                if self.initialized_at is not None
                else None
            ),
        )
        if self.geometry is not None:
            info.update(
                {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in self.geometry.items()
                }
            )
            info["geometry"] = (
                "VALIDATED_CORNERS"
                if self.geometry["quad"] is not None
                else "BOUNDS_ONLY"
            )
            info["source_age_seconds"] = max(0.0, now - self.geometry["timestamp"])
        return info


def diagnostic_text(data):
    return (
        "Stone: "
        + data.get("localization", "PENDING")
        + " | Geometry: "
        + data.get("geometry", "UNVERIFIED")
        + " | Surface: "
        + data.get("visibility", {}).get("state", "UNKNOWN")
        + " | Grip: "
        + data.get("grip", {}).get("source", "UNAVAILABLE")
        + " | Recording: " + data.get('recording',{}).get('state','PENDING')
    )
