"""Five-class packet view/closure inference; hidden views never prove absence."""
import json
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
from PIL import Image, ImageOps

from shared.inference.model_registry import ROOT, model_path


LABELS = {
    'back side': 'back_side',
    'mouth open': 'mouth_open',
    'strip present': 'strip_present',
    'strip hidden': 'strip_hidden',
    'sealed': 'sealed',
}


class StablePacketState:
    """Smooth the display; return explicit freshness for process evidence."""
    def __init__(self, labels, config):
        self.labels, self.config = labels, config
        self.reset()

    def reset(self):
        self.ema = self.previous_gray = None
        self.locked = self.candidate = None
        self.streak = self.cooldown = 0

    def motion(self, frame):
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        score = float(np.mean(cv2.absdiff(self.previous_gray, gray))) if self.previous_gray is not None else 0.
        self.previous_gray = gray
        return score

    def update(self, scores, raw_status, motion_score):
        # No first-frame exception: every initial state needs stable observations.
        fresh = False
        if motion_score > self.config['motion_threshold']:
            self.cooldown = self.config['motion_cooldown_frames']
            self.candidate, self.streak = None, 0
        elif self.cooldown:
            self.cooldown -= 1
            self.candidate, self.streak = None, 0
        else:
            alpha = self.config['smoothing_alpha']
            self.ema = scores.copy() if self.ema is None else (1-alpha)*self.ema+alpha*scores
            order = np.argsort(self.ema)[::-1]
            top, runner_up = map(int, order[:2])
            if (raw_status == self.labels[top] and self.ema[top] >= self.config['switch_confidence']
                    and self.ema[top]-self.ema[runner_up] >= self.config['switch_margin']):
                self.streak = self.streak+1 if self.candidate == top else 1
                self.candidate = top
                if self.streak >= self.config['switch_frames']:
                    self.locked, fresh = top, True
            else:
                self.candidate, self.streak = None, 0
        return dict(display_status=self.labels[self.locked] if self.locked is not None else 'pending',
            display_confidence=float(self.ema[self.locked]) if self.locked is not None else None,
            display_held=not fresh, evidence_fresh=fresh,
            switch_hits=self.streak, switch_required_hits=self.config['switch_frames'],
            motion_score=motion_score, motion_cooldown=self.cooldown,
            smoothed_probabilities=dict(zip(self.labels, map(float, self.ema))) if self.ema is not None else {})


class PacketClassifier:
    def __init__(self, model=None, config=None):
        self.ready = False
        self.info = {'status': 'model_error'}
        try:
            path = Path(model) if model is not None else model_path('sealing.classification')
            self.config = json.loads(Path(config or ROOT / 'configs/sealing_classifier.json').read_text())
            raw_labels = json.loads(path.with_name('classes.json').read_text())
            if isinstance(raw_labels, dict):
                raw_labels = [raw_labels[str(i)] for i in range(len(raw_labels))]
            self.labels = [LABELS[unquote(label).strip().lower()] for label in raw_labels]
            if len(self.labels) != 5 or set(self.labels) != set(LABELS.values()):
                raise ValueError('Expected all five packet classes exactly once')
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
            self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
            inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
            if (len(inputs) != 1 or inputs[0].shape != [1, 3, self.config['size'], self.config['size']]
                    or inputs[0].type != 'tensor(float)' or len(outputs) != 1 or outputs[0].shape != [1, 5]):
                raise ValueError('Expected float32 RGB [1,3,320,320] input and five logits')
            self.input_name = inputs[0].name
            self.mean = np.asarray(self.config['mean'], np.float32)
            self.std = np.asarray(self.config['std'], np.float32)
            if (self.mean.shape != (3,) or self.std.shape != (3,) or not np.isfinite(self.mean).all()
                    or not np.isfinite(self.std).all() or np.any(self.std <= 0)
                    or self.config['resize'] != 'letterbox_black'
                    or not 0 < self.config['confidence'] <= 1
                    or not 0 <= self.config['minimum_margin'] <= 1
                    or self.config['input_scope'] != 'full_frame'
                    or not 0 < self.config['smoothing_alpha'] <= 1
                    or not 0 < self.config['switch_confidence'] <= 1
                    or not 0 <= self.config['switch_margin'] <= 1
                    or type(self.config['switch_frames']) is not int or self.config['switch_frames'] < 1
                    or type(self.config['motion_cooldown_frames']) is not int or self.config['motion_cooldown_frames'] < 0
                    or not np.isfinite(self.config['motion_threshold']) or self.config['motion_threshold'] < 0
                    or not 0 < self.config['max_observation_gap'] <= 2.5):
                raise ValueError('Invalid classifier preprocessing or thresholds')
            self.ready = True
            self.tracker = StablePacketState(self.labels, self.config)
            self.last_timestamp = None
            self.last_result = None
            self.info = dict(status='ready', path=str(path), classes=self.labels,
                             preprocessing=dict(self.config))
        except Exception as exc:
            self.info['message'] = str(exc)

    def reset(self):
        if self.ready:
            self.tracker.reset()
            self.last_timestamp = self.last_result = None

    def preprocess(self, frame):
        """Identical to packet2.preprocess_frame; bag geometry is not an input."""
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        size = self.config['size']
        padded = ImageOps.pad(rgb, (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
        rgb = np.asarray(padded, np.float32)/255.
        return np.ascontiguousarray(((rgb-self.mean)/self.std).transpose(2, 0, 1)[None])

    def classify(self, frame, bag=None, *, timestamp=None):
        if not self.ready:
            return dict(status='model_error', confidence=None, evidence_fresh=False, message=self.info.get('message'))
        try:
            if timestamp is not None:
                if not np.isfinite(timestamp):
                    raise ValueError('Invalid source timestamp')
                if self.last_timestamp is not None:
                    if timestamp <= self.last_timestamp:
                        return dict(self.last_result, evidence_fresh=False, display_held=True, reused_prediction=True)
                    if timestamp-self.last_timestamp > self.config['max_observation_gap']:
                        self.reset()
            if frame is None or frame.size == 0 or min(frame.shape[:2]) < 48:
                self.reset()
                return dict(status='unclear', confidence=None, evidence_fresh=False, message='Camera frame unavailable or too small')
            motion = self.tracker.motion(frame)
            tensor = self.preprocess(frame)
            logits = np.asarray(self.session.run(None, {self.input_name: tensor})[0])
            if logits.shape != (1, 5) or not np.isfinite(logits).all():
                raise ValueError('Invalid five-class logits')
            scores = np.exp(logits[0]-logits.max())
            scores /= scores.sum()
            index = int(scores.argmax())
            confidence = float(scores[index])
            margin = confidence-float(np.partition(scores, -2)[-2])
            status = self.labels[index] if (confidence >= self.config['confidence']
                       and margin >= self.config['minimum_margin']) else 'unclear'
            result = dict(status=status, label=self.labels[index], confidence=confidence,
                        probabilities=dict(zip(self.labels, map(float, scores))),
                        threshold=self.config['confidence'], input_scope='full_frame',
                        timestamp=timestamp, switch_confidence=self.config['switch_confidence'],
                        switch_margin=self.config['switch_margin'],
                        **self.tracker.update(scores, status, motion))
            self.last_timestamp, self.last_result = timestamp, result
            return result
        except Exception as exc:
            self.reset()
            return dict(status='model_error', confidence=None, evidence_fresh=False, message=str(exc))
