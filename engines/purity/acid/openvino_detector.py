"""CPU acid detection using an INT8 YOLO segmentation export."""
from shared.inference.resources import openvino_cpu_config
from pathlib import Path
import hashlib
import json
import threading
import time

import cv2
import numpy as np

from .onnx_detector import Detection


def detector_artifact_sha256(path):
    path = Path(path)
    artifacts = (path, path.with_suffix('.bin')) if path.suffix == '.xml' else (path,)
    digest = hashlib.sha256()
    for artifact in artifacts:
        with artifact.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


class OpenVINOAcidDetector:
    def __init__(self, path):
        import openvino as ov

        self.path = Path(path)
        binary = self.path.with_suffix('.bin')
        for required in (self.path, binary):
            if not required.is_file():
                raise FileNotFoundError(required)
        legacy_metadata = self.path.with_suffix('.json')
        if legacy_metadata.is_file():
            metadata = json.loads(legacy_metadata.read_text())
        else:
            import yaml
            metadata = yaml.safe_load((self.path.parent/'metadata.yaml').read_text())
        names = metadata['names']
        self.names = names if isinstance(names, dict) else dict(enumerate(names))
        if metadata['task'] != 'segment':
            raise ValueError('Expected an acid segmentation export')
        if self.names == {0: 'Acid'}:
            self.input_size, channels, anchors = 640, 37, 8400
        elif self.names == {0: 'Acid-flow', 1: 'rubbed_Mask'}:
            self.input_size, channels, anchors = 416, 38, 3549
        else:
            raise ValueError(f'Unsupported acid detector classes: {self.names}')
        core = ov.Core()
        model = core.read_model(str(self.path))
        self.quantized = any(op.get_type_name() == 'FakeQuantize' for op in model.get_ops())
        if not self.quantized:
            raise ValueError('Expected the selected INT8 acid export')
        size = self.input_size
        if (tuple(model.input().shape) != (1, 3, size, size)
                or model.input().element_type != ov.Type.f32
                or [tuple(x.shape) for x in model.outputs] != [(1, channels, anchors), (1, 32, size//4, size//4)]):
            raise ValueError('Unexpected acid segmentation input or output shape')
        self.compiled = core.compile_model(model, 'CPU', openvino_cpu_config())
        self.output = self.compiled.output(0)
        self.lock = threading.Lock()
        self.model_sha256 = detector_artifact_sha256(self.path)

    @staticmethod
    def preprocess(frame, size=416):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError('Acid detector requires a nonempty BGR image')
        height, width = frame.shape[:2]
        scale = min(size / width, size / height)
        rw, rh = round(width * scale), round(height * scale)
        left = round((size - rw) / 2 - .1)
        top = round((size - rh) / 2 - .1)
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, size-rh-top, left, size-rw-left,
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        return tensor, scale, left, top

    @staticmethod
    def postprocess(raw, shape, scale, left, top, confidence):
        rows = raw[0].T
        score_end = rows.shape[1]-32
        valid = (np.isfinite(rows[:, :score_end]).all(axis=1)
                 & (rows[:, 4] >= confidence) & (rows[:, 2] > 0) & (rows[:, 3] > 0))
        if score_end == 6:
            valid &= rows[:, 4] > rows[:, 5]  # Reject rubbed marks in the older two-class export.
        rows = rows[valid]
        if not len(rows):
            return []
        boxes = rows[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        selected = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), confidence, .45)
        height, width = shape[:2]
        found = []
        for index in np.asarray(selected).reshape(-1):
            x, y, w, h = boxes[index]
            box = (int(np.clip(round((x-left)/scale), 0, width)),
                   int(np.clip(round((y-top)/scale), 0, height)),
                   int(np.clip(round((x+w-left)/scale), 0, width)),
                   int(np.clip(round((y+h-top)/scale), 0, height)))
            if box[2] > box[0] and box[3] > box[1]:
                found.append(Detection(box, float(rows[index, 4])))
        return found

    def predict(self, frame, confidence):
        started = time.perf_counter()
        tensor, scale, left, top = self.preprocess(frame, self.input_size)
        with self.lock:
            raw = self.compiled([tensor])[self.output].copy()
        return self.postprocess(raw, frame.shape, scale, left, top, confidence), (time.perf_counter()-started)*1000
