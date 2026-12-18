"""
LIVE PACKET SEALING CLASSIFIER & TRIGGER SYSTEM
================================================
Classes:
  - Back Side
  - Mouth Open
  - Strip Present
  - Strip hidden
  - sealed

Class decision:
  Uses the model's highest-scoring class. Any business threshold should be
  measured on a separate validation set before being applied here.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Set this to either the model folder or directly to sealing.onnx.
MODEL_LOCATION = Path(r"C:/Users/karth/Downloads/EMBSYS_sealing_models_new/sealing.onnx")
if MODEL_LOCATION.is_dir():
    MODEL_PATH = MODEL_LOCATION / "sealing.onnx"
    CLASSES_PATH = MODEL_LOCATION / "classes.json"
else:
    MODEL_PATH = MODEL_LOCATION
    CLASSES_PATH = MODEL_LOCATION.parent / "classes.json"

CAMERA_INDEX = 0
IMAGE_SIZE = 320
SMOOTHING_ALPHA = 0.40      # Exponential moving average weight (0..1); lower = smoother
CONFIRM_FRAMES = 3          # Consecutive stable frames required to switch to a new class
SWITCH_CONFIDENCE = 0.62    # Minimum smoothed probability (0..1) to switch state
SWITCH_MARGIN = 0.14        # Minimum lead over 2nd-best class to switch state
MOTION_THRESHOLD = 4.5      # Mean grayscale pixel diff above which frame is unstable (hand moving)
MOTION_COOLDOWN_FRAMES = 2  # Wait this many still frames after motion stops before switching

# ImageNet normalization parameters
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Colors for triggers (BGR)
TRIGGER_COLORS = {
    "sealed": (0, 255, 0),             # Green
    "Mouth Open": (0, 0, 255),         # Red
    "Strip Present": (255, 200, 0),     # Cyan / Sky Blue
    "Strip hidden": (0, 165, 255),      # Orange
    "Back Side": (220, 50, 220),        # Purple
}


def load_classes():
    """Loads class names from classes.json."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(f"classes.json not found: {CLASSES_PATH}")

    data = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    if isinstance(data, list):
        names = data
    elif isinstance(data, dict):
        names = [data[str(i)] for i in range(len(data))]
    else:
        raise ValueError("Unsupported classes.json format.")

    return [str(n).replace("%20", " ") for n in names]


def open_camera():
    """Connects to external USB webcam using DirectShow."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, frame = cap.read()
            if ret and frame is not None:
                backend_str = "DirectShow" if backend == cv2.CAP_DSHOW else "Default"
                print(f"[CAMERA] Connected to Camera {CAMERA_INDEX} via {backend_str}.")
                return cap
            cap.release()
    raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}.")


def preprocess_frame(bgr_image, target_size=IMAGE_SIZE):
    """
    Letterbox pad to square and normalize to match PyTorch training transforms.
    """
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    padded = ImageOps.pad(pil_img, (target_size, target_size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))

    arr = np.asarray(padded, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(tensor[None, ...], dtype=np.float32)


def softmax(raw_logits):
    """Converts raw logits into normalized class probabilities."""
    logits = np.asarray(raw_logits, dtype=np.float32).reshape(-1)
    exp = np.exp(logits - np.max(logits))
    return exp / max(float(np.sum(exp)), 1e-12)


def compute_motion_score(prev_gray, frame):
    """Returns mean frame-to-frame difference on a blurred 160x120 grayscale image."""
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if prev_gray is None:
        return 0.0, gray
    diff = float(np.mean(cv2.absdiff(prev_gray, gray)))
    return diff, gray


class StableStateTracker:
    """
    Stabilizes live predictions against hand motion and occlusion in the upper frame
    using motion gating, exponential smoothing, and switch hysteresis.
    """

    def __init__(self, classes):
        self.classes = classes
        self.ema_probs = None
        self.locked_idx = None
        self.candidate_idx = None
        self.candidate_streak = 0
        self.cooldown = 0

    def update(self, raw_logits, motion_score=0.0):
        if len(raw_logits) != len(self.classes):
            raise ValueError(f"Model returned {len(raw_logits)} scores for {len(self.classes)} classes")

        probs = softmax(raw_logits)

        if self.ema_probs is None:
            self.ema_probs = probs.copy()
            self.locked_idx = int(np.argmax(probs))
            return self.classes[self.locked_idx], float(self.ema_probs[self.locked_idx]) * 100.0

        # Hold the last confirmed state while hands are moving in the frame
        if motion_score > MOTION_THRESHOLD:
            self.cooldown = MOTION_COOLDOWN_FRAMES
            self.candidate_streak = 0
            return self.classes[self.locked_idx], float(self.ema_probs[self.locked_idx]) * 100.0

        if self.cooldown > 0:
            self.cooldown -= 1
            return self.classes[self.locked_idx], float(self.ema_probs[self.locked_idx]) * 100.0

        # Smooth probabilities only on stable frames
        self.ema_probs = (1.0 - SMOOTHING_ALPHA) * self.ema_probs + SMOOTHING_ALPHA * probs

        order = np.argsort(self.ema_probs)[::-1]
        top_idx = int(order[0])
        top_prob = float(self.ema_probs[top_idx])
        second_prob = float(self.ema_probs[int(order[1])])
        margin = top_prob - second_prob

        if top_idx == self.locked_idx:
            self.candidate_idx = None
            self.candidate_streak = 0
        elif top_prob >= SWITCH_CONFIDENCE and margin >= SWITCH_MARGIN:
            if top_idx == self.candidate_idx:
                self.candidate_streak += 1
            else:
                self.candidate_idx = top_idx
                self.candidate_streak = 1

            if self.candidate_streak >= CONFIRM_FRAMES:
                self.locked_idx = top_idx
                self.candidate_idx = None
                self.candidate_streak = 0
        else:
            # Uncertain transition (e.g. hand hovering above packet): keep locked state
            self.candidate_streak = 0

        return self.classes[self.locked_idx], float(self.ema_probs[self.locked_idx]) * 100.0


def classify_logits(raw_logits, classes):
    """Return the model's natural argmax and softmax confidence."""
    if len(raw_logits) != len(classes):
        raise ValueError(f"Model returned {len(raw_logits)} scores for {len(classes)} classes")
    probs = softmax(raw_logits)
    top_idx = int(np.argmax(probs))
    return classes[top_idx], float(probs[top_idx]) * 100.0


def draw_text_with_outline(frame, text, pos, text_color, scale=1.1, thickness=2):
    """Draws text with thick black outline for maximum visibility."""
    x, y = pos
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thickness, cv2.LINE_AA)


def main():
    classes = load_classes()
    print(f"[MODEL] Output Classes: {classes}")

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    cap = open_camera()

    tracker = StableStateTracker(classes)
    prev_gray = None
    last_printed_class = None

    print("\n=======================================================")
    print(" LIVE PACKET SEALING CLASSIFIER READY")
    print(" Press 'q' to quit.")
    print("=======================================================\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            motion_score, prev_gray = compute_motion_score(prev_gray, frame)

            # Match training: letterbox the complete 4:3 camera frame.
            input_tensor = preprocess_frame(frame, target_size=IMAGE_SIZE)
            raw_logits = session.run([output_name], {input_name: input_tensor})[0][0]

            pred_class, confidence = tracker.update(raw_logits, motion_score=motion_score)

            # Trigger text and color
            display_text = f"TRIGGER: {pred_class.upper()} ({confidence:.1f}%)"
            display_color = TRIGGER_COLORS.get(pred_class, (0, 255, 0))

            # Print to terminal on class change
            if pred_class != last_printed_class:
                print(f">>> TRIGGER: {pred_class.upper()} ({confidence:.1f}%)")
                last_printed_class = pred_class

            # Render trigger message directly on live feed
            draw_text_with_outline(frame, display_text, (30, 60), display_color, scale=1.1, thickness=2)

            cv2.imshow("Live Packet Sealing Classifier", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera stopped.")


if __name__ == "__main__":
    main()
