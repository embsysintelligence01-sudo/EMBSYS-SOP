"""Run both encoders against a chronological identity verification evidence manifest."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from shared.inference.model_registry import model_path
from engines.Jeweltracker.siglip_vision import SiglipVisionONNX

from .core import Detection, Policy, Verification


def existing_encoder():
    # Load the same feature definition used by the production tracker without
    # importing its Qt UI or initializing the other inference models.
    import os
    import numpy as np
    import onnxruntime
    from shared.compat import bind_definition

    namespace = dict(os=os, np=np, cv2=cv2, onnxruntime=onnxruntime, model_path=model_path)
    if not model_path("shared.identity_features").is_file():
        import torch
        namespace["torch"] = torch
    bind_definition("engines/purity/identity_features.py", "JewelIdModel", namespace)
    return namespace["JewelIdModel"]().features


def run(document, source, output, encoders, policies):
    def image(path, mode):
        path = source / path
        value = cv2.imread(str(path), mode)
        if value is None:
            raise OSError(f"Could not read evidence image {path}")
        return value

    def detections(rows):
        result, frames = [], {}
        for row in rows:
            mask = image(row["mask"], cv2.IMREAD_GRAYSCALE)
            x, y = row["origin"]
            if "frame" in row:
                path = row["frame"]
                if path not in frames:
                    frames[path] = image(path, cv2.IMREAD_COLOR)
                h, w = mask.shape
                crop = frames[path][y:y+h, x:x+w]
            else:
                crop = image(row["image"], cv2.IMREAD_COLOR)
            result.append(Detection(row["key"], crop, mask, (x, y),
                                    str(row["tracker_id"]) if row.get("tracker_id") is not None else None,
                                    row.get("whole", True), row.get("component_of")))
        return result

    def recorded_contact(event, shape):
        path = source / event["record_manifest"]
        record = json.loads(path.read_text())
        if not (record.get("rubbing_verified") is True and
                record.get("rubbing_contact_kind") == "SEGMENTATION" and
                record.get("rubbing_contact_mask_image") and
                record.get("rub_source_timestamp") == event["timestamp"]):
            return None
        mask_path = path.parent / Path(record["rubbing_contact_mask_image"]).name
        local = image(mask_path, cv2.IMREAD_GRAYSCALE)
        x, y = record["rubbing_contact_mask_origin"]
        h, w = local.shape
        if x < 0 or y < 0 or x+w > shape[1] or y+h > shape[0]:
            raise ValueError(f"Contact mask from {path} lies outside the evidence frame")
        contact = np.zeros(shape, dtype=bool)
        contact[y:y+h, x:x+w] = local > 0
        return contact

    output.mkdir(parents=True, exist_ok=False)
    registration = document["registration"]
    registered = dict(zip([str(row["jewel_id"]) for row in registration["detections"]],
                          detections(registration["detections"])))
    if len(registered) != len(registration["detections"]):
        raise ValueError("Duplicate permanent Jewel ID")
    labs = {name: Verification(encode, output / name, policies[name]) for name, encode in encoders.items()}
    for lab in labs.values():
        lab.register(registration["timestamp"], registered)
    truth, snapshots = {}, {}
    prior_at = registration["timestamp"]
    for event in document["events"]:
        kind, at = event["type"], event["timestamp"]
        if at < prior_at:
            raise ValueError("Events must be in chronological order")
        prior_at = at
        if kind in {"inventory", "during", "after"}:
            observed = detections(event["detections"])
            if len({d.key for d in observed}) != len(observed):
                raise ValueError("Detection keys must be unique within each frame")
            whole_keys = {d.key for d in observed if d.whole}
            if any(d.component_of is not None and d.component_of not in whole_keys for d in observed):
                raise ValueError("A fragment's component_of must name a whole detection in the same frame")
        if kind == "during":
            stone = image(event["stone_mask"], cv2.IMREAD_GRAYSCALE)
            contact = None
            if event.get("record_manifest"):
                if event.get("verified_contact_mask"):
                    raise ValueError("Choose one source of verified rubbing contact")
                contact = recorded_contact(event, stone.shape)
            elif event.get("verified_contact_mask"):
                contact = image(event["verified_contact_mask"], cv2.IMREAD_GRAYSCALE)
        if kind == "begin" and "expected_jewel_id" in event:
            expected = event["expected_jewel_id"]
            truth[event["activity_id"]] = str(expected) if expected is not None else None
        for name, lab in labs.items():
            if kind == "inventory":
                lab.inventory(at, observed)
            elif kind == "begin":
                original = event.get("original_jewel_id")
                snapshots[name, event["activity_id"]] = lab.begin(
                    event["activity_id"], at, event["status"], str(original) if original is not None else None)
            elif kind == "during":
                lab.during(at, observed, stone, contact)
            elif kind == "end":
                lab.end(at)
            elif kind == "after":
                lab.after(at, observed)
            elif kind == "close":
                lab.close()
            else:
                raise ValueError(f"Unknown evidence event {kind!r}")
    comparison = {}
    for name, lab in labs.items():
        live_images, live_seconds = lab.images_encoded, lab.encoding_seconds
        results = lab.stop()
        labeled = []
        for row in results:
            key = row["activity_id"]
            row["before_snapshot"] = str(Path(name) / snapshots[name, key])
            if key in truth:
                row["expected_jewel_id"] = truth[key]
                labeled.append(row)
        comparison[name] = dict(
            policy=asdict(lab.policy), images_encoded_through_close=live_images,
            seconds_encoding_through_close=live_seconds,
            images_encoded_after_stop=lab.images_encoded-live_images,
            seconds_encoding_after_stop=lab.encoding_seconds-live_seconds,
            assigned=sum(row["predicted_jewel_id"] is not None for row in results),
            labeled=len(labeled),
            correct_assignments=sum(row["predicted_jewel_id"] == row["expected_jewel_id"]
                                    and row["predicted_jewel_id"] is not None for row in labeled),
            incorrect_assignments=sum(row["predicted_jewel_id"] != row["expected_jewel_id"]
                                      and row["predicted_jewel_id"] is not None for row in labeled),
            abstentions=sum(row["predicted_jewel_id"] is None for row in labeled),
            activities=results)
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--siglip-model", type=Path, default=model_path("purity.siglip"))
    parser.add_argument("--siglip-min", type=float, default=.80)
    parser.add_argument("--resnet-min", type=float, default=.80)
    parser.add_argument("--siglip-margin", type=float, default=.04)
    parser.add_argument("--resnet-margin", type=float, default=.04)
    args = parser.parse_args()
    if not all(0 < value < 1 for value in (args.siglip_min, args.resnet_min,
                                           args.siglip_margin, args.resnet_margin)):
        parser.error("Cosine thresholds and margins must be between zero and one")
    document = json.loads(args.manifest.read_text())
    siglip = SiglipVisionONNX(args.siglip_model)
    run(document, args.manifest.resolve().parent, args.output,
        {"siglip2": lambda crops: [siglip.embed(crop) for crop in crops], "resnet18": existing_encoder()},
        {"siglip2": Policy(similarity=args.siglip_min, margin=args.siglip_margin),
         "resnet18": Policy(similarity=args.resnet_min, margin=args.resnet_margin)})


if __name__ == "__main__":
    main()
