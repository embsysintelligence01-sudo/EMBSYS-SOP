"""Non-executable audit snapshot; retains arrays without asserting a new identity match."""

import math
from collections import deque
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

from services.evidence import publish


SCHEMA = "embsys.identity.v2"


def plain(value, depth=0):
    if depth > 16:
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple, deque, set)):
        return [plain(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    if hasattr(value, "tolist"):
        return plain(value.tolist(), depth + 1)
    if hasattr(value, "__dict__"):
        return {
            k: plain(v, depth + 1)
            for k, v in vars(value).items()
            if not k.startswith("_")
            and k
            not in ("model", "extractor", "backend", "dispatcher", "lock", "session")
        }
    return None


def identity_snapshot(worker):
    """Copy only the identity fields and arrays used by the historical audit."""
    import numpy as np

    arrays = {}

    def feature(key, value):
        if value is not None:
            array = np.asarray(value)
            if array.size and array.dtype.kind in "fiu":
                arrays[key] = np.array(array, copy=True, order="C")
                return key
        return None

    with getattr(worker, "lock", nullcontext()):
        tracks = []
        jewels = getattr(getattr(worker, "continuous_monitor", None), "jewels", {})
        for track in getattr(worker, "tracks", ()):
            jid = int(track.id)
            item = {"id": jid}
            for key in ("pos", "box", "det_box", "state", "last_seen", "det_seen"):
                item[key] = plain(getattr(track, key, None))
            item["evidence_image"] = jewels.get(jid, {}).get("image")
            appearance = getattr(track, "app", None)
            if appearance:
                item["appearance"] = {
                    "pixels": plain(appearance.get("pixels")),
                    "chain": plain(appearance.get("chain")),
                    "colour": feature(f"j{jid}_colour", appearance.get("colour")),
                    "embedding": feature(f"j{jid}_embedding", appearance.get("emb")),
                }
            tracks.append(item)

        model = getattr(worker, "id_model", None)
        gallery = {"ready": bool(getattr(model, "ready", False)), "labels": []}
        # Identity training can still be running during a live checkpoint.
        if gallery["ready"]:
            gallery["labels"] = plain(getattr(model, "labels", ()))
            gallery["embeddings"] = feature("gallery_embeddings", getattr(getattr(model, "index", None), "vecs", None))
            gallery["owners"] = feature("gallery_owners", getattr(model, "owner", None))
            gallery["weights"] = feature("gallery_weights", getattr(model, "W", None))
            gallery["bias"] = feature("gallery_bias", getattr(model, "b", None))
            gallery["slic_signatures"] = {
                str(jid): [
                    {"regions": feature(f"j{jid}_slic_{i}_regions", regions),
                     "weights": feature(f"j{jid}_slic_{i}_weights", weights),
                     "pixels": int(pixels)}
                    for i, (regions, weights, pixels) in enumerate(signatures)
                ]
                for jid, signatures in sorted(getattr(model, "sigs", {}).items())
            }
        metadata = dict(tracks=tracks, gallery=gallery, mode=getattr(worker, "mode", "UNKNOWN"),
                        frame_wh=plain(getattr(worker, "frame_wh", None)))
    return metadata, arrays


def _feature_archive(directory, arrays):
    import numpy as np

    if not arrays:
        return None, 0
    digest = sha256()
    for key, array in sorted(arrays.items()):
        digest.update(repr((key, array.dtype.str, array.shape)).encode())
        digest.update(memoryview(array).cast("B"))
    path = directory / f"identity-features-{digest.hexdigest()}.npz"
    if not path.exists():
        fd, temporary = tempfile.mkstemp(prefix=".identity-features-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    # The subsequent metadata publish syncs the directory after the rename.
    return path.name, path.stat().st_size


def publish_identity(directory, stage, testing, snapshot):
    """Publish one authoritative manifest following its immutable feature data."""
    started = time.perf_counter()
    directory = Path(directory)
    metadata, arrays = snapshot
    archive, feature_bytes = _feature_archive(directory, arrays)
    path = directory / "identity.json"
    publish(path, dict(schema=SCHEMA, stage=stage, testing=testing,
                       identity=metadata, feature_archive=archive))
    return dict(stage=stage, serialization_seconds=time.perf_counter()-started,
                metadata_bytes=path.stat().st_size, feature_bytes=feature_bytes)


def load_historical_testing(path):
    """Read the testing summary from old snapshots without loading pixel arrays."""
    decoder = json.JSONDecoder()
    with Path(path).open() as stream:
        prefix = stream.read(65536)
        first = prefix.lstrip().removeprefix("{").lstrip()
        if first.startswith('"testing"'):
            value = first[len('"testing"'):].lstrip().removeprefix(":").lstrip()
            while True:
                try:
                    return decoder.raw_decode(value)[0]
                except json.JSONDecodeError:
                    more = stream.read(65536)
                    if not more:
                        raise
                    value += more
        stream.seek(0)
        return json.load(stream)["testing"]
