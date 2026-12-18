"""Jewel Guard: continuous jewel tracking, rubbing and acid evidence capture.

Run ./run_tracker_slic.sh for version 6 SLIC identity tracking. Draw the bench ROI and, optionally, the stone test-position
ROI once. Initial IDs/crops have a two-second target. In-hand/under-hand history
associates a rubbing cycle; a completely lost track is reported as missed.
Timestamped frames are recorded independently of model speed. New rubbing masks
and the acid baseline share camera frames. One acid detection triggers a
five-second reaction window, with recorded-clip recovery for live misses.
No Ready, Retake or Retry handoff is required. The session PDF includes actual
acid-model output and separate tracking/rubbing evidence notes. Unsupported
stone-risk, weight and thread sections are omitted. After all results, Packet
Sealing + OCR continues with the same jewel identities and saves linked evidence.
"""
from shared.paths import PURITY_DATA, SEALING_DATA
from engines.purity.selective_recovery import RECOVERY_MODES
from model_registry import model_path, asset_dir, resolve_model
from engines.purity.box_trigger import pixel_box, draw_hand_preview
from engines.purity.hand_entry import GOLD_MAX_AGE, MASK_PREVIEW_SECONDS, RETURN_WINDOW, SIMPLIFIED, TRIGGER_MODES, WITHOUT_GRIP, registered_home
from engines.purity.rub_completion import outside_stone
from shared.compat import bind_definition
from shared.inference.resources import (InferenceResources, RESOURCE_MODES, configure_cpu_libraries,
                                        native_budget, native_threads)
from shared.camera.resolution import REFERENCE_SIZE, RESOLUTIONS, pixel_scale, project_points
from shared.evidence.rubbing_display import rubbing_contact, rubbed_mark
import math
import copy
import os
import sys
import time
import json
import threading
import uuid
import socket
from urllib.parse import quote, urlparse

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

# never let ultralytics pip-install packages on its own (it tries to when loading the ONNX models)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

# torch's OpenMP threads sleep between frames instead of spin-waiting (must be set before torch loads)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

# torch (via ultralytics) must load before PyQt5, otherwise on Windows its DLLs fail with WinError 1114
from ultralytics import YOLO
import onnxruntime
import torch

# CPU budget. Several models run side by side (jewel YOLO, stone, rubbing, acid and SigLIP2, all in
# onnxruntime). By default each grabs every core and keeps its threads spinning between runs: measured live
# (14-10 16:25) 8 threads at ~90 % each and the PC at 100 % while the jewels just lay there. So each
# onnxruntime model gets ORT_THREADS threads that sleep when idle, and torch TORCH_THREADS.
ORT_THREADS = 2
JEWEL_MODEL_THREADS = 2   # reserve CPU for concurrent mask, acid and evidence capture
TORCH_THREADS = 4
torch.set_num_threads(TORCH_THREADS)
# ultralytics resets torch to its NUM_THREADS (8 here) in select_device() on every model's first predict
import ultralytics.utils.torch_utils as _ul_torch_utils
_ul_torch_utils.NUM_THREADS = TORCH_THREADS
_OrtSession = onnxruntime.InferenceSession


class _BudgetSession(_OrtSession):
    """onnxruntime.InferenceSession with the thread budget (ultralytics creates its ONNX sessions itself)."""

    def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
        so = sess_options or onnxruntime.SessionOptions()
        jewel = isinstance(path_or_bytes, str) and os.path.basename(path_or_bytes) == JEWEL_MODEL_FILE
        so.intra_op_num_threads = native_threads(JEWEL_MODEL_THREADS if jewel else ORT_THREADS)
        so.inter_op_num_threads = 1
        for key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
            try:
                spinning = so.get_session_config_entry(key)
            except RuntimeError:
                spinning = None
            if spinning != "0":
                so.add_session_config_entry(key, "0")
        super().__init__(path_or_bytes, so, *args, **kwargs)


onnxruntime.InferenceSession = _BudgetSession
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from jewel_capture import jewellery_mask, jewel_crop, ring_shape
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from PyQt5 import QtCore, QtGui, QtWidgets
from acid_test.integration import AcidTestThread, AcidModelCache
from live_pipeline import InferenceDispatcher, StaleInference, LatestPreview
from stone_onnx import StoneOnnxModel
from int8_models import OpenVINOYolo
from jewel_identity import IdentityMatcher
from rub_preparation import RubPhotoModels, RubCycle, StoneCleanup, draw_acid_roi, render_rub_preview
from auto_testing import StoneSettling
from continuous_testing import ContinuousMonitor, draw_workflow, PHASE_TITLES, recording_assignment
from session_evidence import prediction_text
from engines.purity.result_status import material_result_text
from engines.purity.tracking_optimization import (EVIDENCE_MODES, ExperimentalConfiguration, TRACKING_MODES,
    make_strategy, original_matcher, diagnostics_text as tracking_diagnostics_text)
from engines.purity.reaction_jobs import CLASSIFICATION_MODES
from linux_camera_controls import LINUX_AF_DEFAULT, apply_linux_antiflicker

# OpenCV's Linux wheel sets paths to its own Qt plugins during import. The
# GUI uses PyQt5's Qt build, so those plugins cannot be used by QApplication.
if sys.platform.startswith("linux"):
    for _qt_env in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "/cv2/qt/" in os.environ.get(_qt_env, "").replace("\\", "/"):
            os.environ.pop(_qt_env, None)

# models, settings, captures and the log live next to the .exe when built with PyInstaller
# (build_jewel_tracker.ps1), else next to this script
SCRIPT_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else str(PURITY_DATA)
LOG_FILE = os.path.join(SCRIPT_DIR, "jewel_guard.log")
# One fixed-320 gold segmentation model serves both bench tracking and
# gold-on-stone rubbing. No fallback to the old jewel/rubbing models.
JEWEL_MODEL_FILE = "gold_int8.xml"
MODEL_PATH = str(model_path("purity.small_jewel_int8"))
ZONES_FILE = os.path.join(SCRIPT_DIR, "zones.json")
CAPTURE_DIR = os.path.join(SCRIPT_DIR, "captures")  # stone-placed captures: annotated image + jewel crops
CAMERA_FILE = os.path.join(SCRIPT_DIR, "camera.json")
# camera connections (editable in the top bar, saved to camera.json)
CAMERA_MODES = {"usb": "USB camera", "network": "Network (router/Wi-Fi)", "direct": "Direct Ethernet",
                "custom": "Custom URL"}
USB_RESOLUTIONS = list(RESOLUTIONS)
DEFAULT_CAMERAS = {'mode': 'usb', 'usb': {'index': 0, 'resolution': '2560x1440'}, 'network': {'ip': '', 'user': '', 'password': '', 'channel': 1, 'subtype': 0}, 'direct': {'ip': '', 'user': '', 'password': '', 'channel': 1, 'subtype': 0}, 'custom': {'url': '0'}}
# Private migrated defaults preserve the local camera setup without embedding credentials.
from pathlib import Path as _Path
_private_camera_defaults = _Path(SCRIPT_DIR) / "camera_defaults.local.json"
if _private_camera_defaults.is_file():
    DEFAULT_CAMERAS.update(json.loads(_private_camera_defaults.read_text()))
RTSP_PORT = 554
CAPTURE_MEDIAN_FRAMES = 5     # the still capture is the median of this many recent frames

# ---------------- tuning ----------------
# kept low on purpose: spread-out chains score only ~0.2-0.45; the gold colour check below
# removes the extra false positives a low threshold lets through
CONF = 0.15
# The end application runs on CPU only. Measured on a Ryzen 5 6600H CPU, detection on the ROI:
#   imgsz 640: ~275 ms/frame   imgsz 384: ~155 ms   imgsz 320: ~115 ms, still all 3 test jewels
#   (small piece confidence 0.62-0.73 vs 0.87-0.90 at 640). An ONNX export was no faster.
DEVICE = "cpu"             # "cpu" for the end application; "0" would use a CUDA GPU while developing
IMGSZ = 320
RING_MAX_DIAMETER_PX = 150 # a closed loop smaller than this (outer diameter, px) is a finger ring
AUTO_COUNT_S = 1.7  # IDs/raw crops use the remaining budget in the 2-second initial window
CAPTURE_PRESENCE = 0.3     # a jewel counts when seen in this share of the frames of the last AUTO_COUNT_S
                           # (tiny pieces like earrings score ~0.2-0.3 and blink in and out of single frames)
CAPTURE_STRONG = 0.6       # jewels seen this often define "steady" (a blinking earring must not hold it up)
CAPTURE_STEADY_S = 0.3     # capture when the clearly present jewels have not changed for this long
REGISTRATION_WINDOW_S = 3.
REGISTRATION_STEADY_S = 1.
CAPTURE_IMGSZ = 320        # fixed input size of the INT8 jewellery export
CLUSTER_PX = 40            # detections this close in different frames are the same jewel
CLUSTER_IOU = 0.5          # ... and so are detections whose boxes overlap this much (IoU)
CAPTURE_EXTRA_CONF = 0.5   # the sharper pass adds a piece never seen live only when this sure (and >= EDGE_MARGIN_PX
                           # inside the ROI: on 14-10 15:48 it added a gold-ish spot on the bench edge)         # auto count: the bench count must be this steady before locking
STONE_DARK_V = 100         # a drawn stone counts as placed when most of its area is this dark (HSV V)
STONE_PRESENT_RATIO = 0.3   # (only for a drawn stone, when the stone can't be found automatically)
GATE_PX = 80               # max jump between consecutive frames
REACQ_SPEED_PX_S = 600     # search radius grows this fast while a jewel is unseen
SIZE_WEIGHT = 60           # penalty for size mismatch when matching
EDGE_MARGIN_PX = 40        # "lost close to the ROI boundary"
EDGE_GRACE_S = 1.0         # lost near boundary this long -> LEFT ROI ...
STILL_THERE_NCC = 0.8      # ... unless its spot still looks as when last detected (correlation of the grey patch):
                           # a tiny earring near the ROI edge that the detector keeps missing is still lying there
                           # (14-10: repeated false "J3 left the ROI" / "back inside" for an earring 35-50 px inside)
OUT_FRAMES = 3             # seen outside ROI this many frames -> LEFT ROI
STREAM_TIMEOUT_S = 3.0     # no new camera frame this long while locked -> alert
ALERT_BEEP_S = 2.0         # beep this long after an alert

# gold colour check (OpenCV HSV: H 0-179, S/V 0-255), applied to each detection's mask.
# White bench and very dark pixels (touchstone, shadows) are ignored; of the rest, at least
# GOLD_MIN_FRAC must be gold-coloured or the detection is dropped as a false positive.
GOLD_H = (8, 35)
GOLD_S_MIN = 40
GOLD_V_MIN = 80
BG_WHITE_S_MAX, BG_WHITE_V_MIN = 40, 170
BG_DARK_V_MAX = 60
GOLD_MIN_FRAC = 0.30
GOLD_MIN_PX = 30           # fewer non-background pixels than this -> not a jewel
# Skin passes the gold check above (hue 8-35 covers it). Measured on the 14-10 11:53 recording: the operator's
# fingers H 10-13, S ~190 (60-99 % of their pixels match below); the jewels H 16-24, S 60-90 (0-6 % match).
# A low-confidence detection on the fingertip beside the stone was taken for the jewel being rubbed and then
# raised a false "J2/J3 MISSING - left the ROI".
SKIN_H_MAX = 14            # skin: hue <= this ...
SKIN_S_MIN = 110           # ... and strongly saturated (gold here is S 60-90)
SKIN_MAX_FRAC = 0.35       # more skin than this among the non-background pixels -> a hand, not a jewel
MERGE_GAP_PX = 40          # detections whose masks come this close are pieces of one jewel
                           # (a spread-out chain's masks miss the thin strands, leaving ~30 px gaps)
                           # and are merged; ~1 cm at the current camera height, so keep
                           # separate jewels further apart than that
SHOW_REJECTED = False      # True: draw dropped (not gold) detections in dark red, for tuning

# rubbing check: the visual part of R:\Rubbing_Dept_Roha\run-local4.py (no audio)
STONE_MODEL_PATH = str(model_path("purity.stone"))
RUB_GOLD_MODEL_PATH = MODEL_PATH  # same loaded model as jewellery tracking
# Automatic stone detection runs the INT8 model on each newest available frame.
STONE_RESULT_MAX_AGE_S = 1.0   # discard delayed results during CPU contention
STONE_CONF = 0.20              # minimum stone model confidence
STONE_PRESENT_S = 2.5          # maximum age for a successful model observation
RUB_GOLD_CONF = 0.15           # gold-on-stone confidence, matching bench detection
RUB_MIN_MASK_PX = 80           # run-local4 GOLD_MIN_MASK_PIXELS
RUB_MIN_INSIDE_RATIO = 0.50    # run-local4 GOLD_MIN_INSIDE_STONE_RATIO
RUB_MOVE_PX = 1.5              # run-local4 RUBBING_MIN_CENTROID_MOVE is 0.5 px at 640x480; x3 for 1080p
RUB_MOVE_WINDOW = 3            # three fresh jewellery movements relative to the stone
RUB_CONFIRM_S = 0.6            # seconds of rubbing credited to one jewel -> RUBBED (stands in for audio)
RUB_GAP_S = 0.5                # rubbing pauses shorter than this still count as continuous
# Stone masks reuse the full-frame bench prediction; no second model call.
RUB_STONE_MIN_IOU = 0.70
RUB_STONE_MAX_CENTER_RATIO = 0.15  # displacement / average stone diagonal during inference
RUB_STONE_JITTER_PX = 3.0          # stabilize small box changes for relative motion
RUB_GRACE_S = 2.0              # rubbing seen this recently: an unseen jewel is RUBBING, not MISSING
# One scheduled jewellery inference serves tracking and stone masking.
LIVE_RESULT_MAX_AGE_S = 0.5
PREVIEW_INTERVAL_MS = 67  # ~15 FPS leaves CPU capacity for screen sharing/recording
PREVIEW_MAX_WIDTH = 1280
STONE_MARGIN_PX = 40           # "on the stone" includes this margin around the stone box
# Rubbing focus: while a jewel is rubbed the others rest on the bench. The rubbing check (~100 ms, 10x/s) and the
# jewel YOLO (85-180 ms every frame) together saturated the CPU and the video hung, so while rubbing is seen the
# resting jewels are held in place and the jewel YOLO only runs once per RUB_FOCUS_CHECK_S to confirm they are
# still there. Any change on the bench (a resting jewel moved or gone, a jewel put back) -> full tracking.
RUB_FOCUS = False              # off: since the CPU fixes it is not needed, and it held boxes of jewels taken away
RUB_FOCUS_CHECK_S = 1.0        # bench check while rubbing
RUB_FOCUS_EXIT_S = 2.0         # no rubbing for this long -> full tracking again
RUB_FOCUS_MATCH_PX = 40        # a resting jewel's detection must be within this of where it rests
RUB_FOCUS_COOLDOWN_S = 3.0     # after the bench changed, full tracking for at least this long
DONE_SETTLE_S = 2.0            # rubbed (and acid tested) jewel lying still off the stone this long -> DONE
SETTLE_SPEED_PX_S = 40

# Temporal acid capture and models are local to acid_test/.
ACID_REQUIRED = True  # DONE requires a completed temporal classification.

# keeping IDs on their jewel (the similarity cues): see Worker.update_tracks
APP_WEIGHT_PX = 150        # colour mismatch (1 - Bhattacharyya) in px of matching cost while tracked
TYPE_MISMATCH_PX = 400     # chain vs solid piece, in px of matching cost while tracked
# ---- v4 tracking: gold-model boxes followed by position; identity from a per-session ResNet18 ID model ----
OUTSIDE_MARGIN_PX = 150    # the jewel detector also looks this far outside the ROI, so a jewel's centre can be
                           # seen leaving it: centre outside the ROI for OUT_FRAMES frames = "MISSING - left the
                           # ROI". That is the only missing alert (16-10). The detector input grows with the
                           # strip so jewels keep their size in it (150 px at 320 alone lost an earring in 20/20
                           # frames; at 384 both earrings 20/20, 166 ms vs 125 ms per frame).
TRACK_KEEP_S = 1.0         # a jewel unseen longer than this is no longer followed by position
# A jewel out of sight (16-10): its own pixels from the last detection are looked at. Same as before -> still lying
# there (only not detected). Mostly white bench -> removed from there. Anything else (dark, skin, sandal) -> a hand
# over it: no alert. Removed and neither rubbed nor seen again within REMOVED_ALERT_S -> "MISSING - removed".
SPOT_WHITE = 0.7           # share of the jewel's pixels showing white bench -> removed
# "Missing" only when no hand is there (17-10): hands over the bench move, so the bench is "still" when nothing
# moves in the ROI between frames (1/8 scale grey, exposure-matched). Cables and other still things never count.
MOTION_DIFF = 25           # grey-level change between frames that counts as movement
MOTION_MIN_FRAC = 0.002    # moving pixels (share of the ROI) above this = a hand / arm moving
BENCH_STILL_S = 1.0        # "MISSING - removed" only after the bench has been still this long
REMOVED_ALERT_S = 2.0      # time to carry a jewel to the stone (rubbing seen -> no alert) or to put it back
OUT_FOLLOW_GAP_S = 0.3     # a box outside the ROI is only taken by a jewel seen this recently ...
OUT_FOLLOW_PX = 120        # ... and this close to where it was going (followed out, not jumped to)
STABLE_S = 0.8             # a detection that has not moved for this long is identified by the ID model
STABLE_MOVE_PX = 15        # ... "not moved": centre within this of the previous frame's (and boxes overlapping)
ID_MIN_PROB = 0.6          # ID model: a stable detection is taken for a jewel at this probability or more
ID_RETRY_S = 0.4           # retry unresolved crops as finger coverage/visibility changes
ID_SWAP_PROB = 0.8         # a followed jewel the model says is another one this surely -> IDs corrected
ID_SAMPLES = 48            # turned / scaled / re-lit copies of each capture crop to learn from
ID_NEG_SAMPLES = 60        # bench and stone crops (rub marks): the "not a jewel" class
ID_CROP_PAD = 0.12         # crop = detection box plus this share around it
RESNET18_FILE = "resnet18-f37072fd.pth"  # torchvision's ImageNet ResNet18, kept in weights\ ...
RESNET18_ONNX = "resnet18_features.onnx"  # ... and exported without its last layer (512 features) for
                                          # onnxruntime: 20 ms per crop vs 34 ms in torch, same output
APP_MOVING_PX = 250        # version 6 signature mismatch cost
SIG_VETO_MARGIN = 0.30     # version 6 contested identity veto
ID_CROP_MAX = 256          # crops are shrunk to this first (ResNet18 sees 224 px): turning a 1000 px necklace crop
                           # made training take 25 s
MOVE_EMA = 0.4             # movement score: smoothed centre jitter (px per frame); the rubbed jewel moves most
REID_AFTER_S = 0.5         # unseen longer than this: matched back by fingerprint, not position
REID_MIN_SIM = 0.45        # a detection less similar than this is never taken for a lost jewel ...
REACQ_COVER = 0.6          # ... unless it covers this share of the lost jewel's last box: then it is that jewel
                           # (16-10: J1's track had followed one piece of a necklace while it was lifted; put back,
                           # the whole necklace was detected around that box but its fingerprint did not match)
# Rub marks on the touchstone look like gold to the detector and can grow to a jewel's size, so on the
# stone area is ignored and colour AND SigLIP2 must each match the jewel. Measured: the red necklace
# moved 0.96 / 0.87, a large rub mark against it 0.45 / 0.68.
ON_STONE_MIN_COLOUR = 0.80
ON_STONE_MIN_SIGLIP = 0.80
BENCH_BEATS_STONE_SIM = 0.70  # a bench detection this similar to a jewel held on the stone takes its ID
CHAIN_MIN_HOLES = 3        # link holes in the Otsu mask -> chain (measured: chains 7-8, solid pieces 0-1)
CHAIN_HOLE_MIN_PX = 12
SIGLIP_BACKEND_DIR = r"R:\similarity_check\desktop_backend"  # where the SigLIP2 model comes from
SIGLIP_FILE = "siglip2-base-patch32-256_vision_encoder.sim.onnx"   # SigLIP2 vision encoder: fingerprint + type
SIGLIP_MODEL = str(model_path("purity.siglip"))

COLORS = {"OK": (0, 200, 0), "OCCLUDED": (0, 200, 255), "RUBBING": (0, 140, 255),
          "LEFT_ROI": (0, 0, 255), "MISSING": (0, 0, 255)}
DONE_COLOR = (255, 255, 0)       # rubbed and placed back
RUBBED_COLOR = (255, 0, 255)     # rubbed, not placed back yet
ACID_COLOR = (0, 255, 255)       # rubbed and acid tested, not placed back yet
ROI_COLOR = (255, 200, 0)
STONE_COLOR = (255, 120, 0)
RUB_GOLD_COLOR = (0, 215, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def to_poly(pts):
    return np.array(pts, np.int32).reshape(-1, 1, 2) if pts and len(pts) >= 3 else None


bind_definition('shared/inference/gold_dispatcher.py', 'SharedGoldModel', globals())


# ---------------- camera ----------------
bind_definition('shared/camera/acquisition.py', 'dahua_url', globals())


bind_definition('shared/camera/acquisition.py', 'local_ipv4s', globals())


bind_definition('shared/camera/acquisition.py', 'unreachable_hint', globals())


# Anti-flicker for the USB camera, ported from R:\prototype_app\vision_app.py (verified there): a manual shutter
# that is a whole multiple of the mains light's half-period (10 ms at 50 Hz, 8.33 ms at 60 Hz) catches the same
# amount of light in every row and frame. Through DirectShow CAP_PROP_EXPOSURE is a log2 stop (1/100 s -> -6.64);
# some drivers want absolute 0.1 ms units instead, tried when the log2 write does not stick.
AF_DENOM_RANGE = (8, 200)      # shutter 1/N s: 1/8 s (125 ms, brightest) .. 1/200 s (5 ms, darkest)
AF_DEFAULT = (dict(LINUX_AF_DEFAULT) if sys.platform.startswith("linux") else
              {"enabled": False, "mains_hz": 50, "shutter_denom": 100})
AF_CHECK_AFTER_S = 4.0         # after applying, compare the measured flicker with before
# A fixed shutter is longer than what auto exposure picked under bright light: measured 15-10 on the Dell WB3023
# 13 % (15.6 ms) to 46 % (31 ms) of the frame burnt pure white. Gain is already at its minimum there, so the
# camera's brightness is stepped down until at most AF_MAX_CLIPPED of the frame is clipped.
AF_MAX_CLIPPED = 0.02
AF_BRIGHTNESS_STEPS = (96, 64, 32, 0)
AF_SETTLE_S = 1.2              # the webcam needs ~1 s to settle after a change


bind_definition('shared/camera/acquisition.py', 'af_flicker_note', globals())


bind_definition('shared/camera/acquisition.py', 'apply_usb_antiflicker', globals())


bind_definition('shared/camera/acquisition.py', 'clipped_share', globals())


bind_definition('shared/camera/acquisition.py', 'FlickerMeter', globals())


bind_definition('shared/camera/acquisition.py', 'open_usb_camera', globals())


bind_definition('shared/camera/acquisition.py', 'RTSPGrabber', globals())


# ---------------- tracking ----------------
bind_definition('shared/tracking/observations.py', 'Det', globals())


bind_definition('shared/tracking/observations.py', 'touching', globals())


bind_definition('shared/tracking/observations.py', 'merge_dets', globals())


bind_definition('shared/tracking/observations.py', 'merge_pieces', globals())


bind_definition('shared/tracking/observations.py', 'gold_fraction', globals())


bind_definition('shared/tracking/observations.py', 'otsu_jewel_mask', globals())


bind_definition('shared/tracking/observations.py', 'count_link_holes', globals())


bind_definition('shared/tracking/observations.py', 'appearance', globals())


bind_definition('shared/tracking/observations.py', 'siglip_mask', globals())


bind_definition('shared/tracking/observations.py', 'siglip_embed', globals())


bind_definition('shared/tracking/observations.py', 'similarity', globals())


bind_definition('shared/tracking/observations.py', 'colour_similarity', globals())


bind_definition('shared/tracking/observations.py', 'Track', globals())


bind_definition('shared/tracking/observations.py', 'box_iou', globals())


bind_definition('shared/tracking/observations.py', 'dashed_rect', globals())


bind_definition('shared/tracking/observations.py', 'crop_box', globals())


bind_definition('shared/tracking/observations.py', 'augment', globals())


bind_definition('engines/purity/identity_features.py', 'JewelIdModel', globals())


bind_definition('engines/purity/live_rubbing.py', 'spot_patch', globals())


bind_definition('engines/purity/live_rubbing.py', 'largest_component', globals())


bind_definition('engines/purity/live_rubbing.py', 'StoneWatcher', globals())


bind_definition('engines/purity/live_rubbing.py', 'stone_observation_matches', globals())


bind_definition('engines/purity/live_rubbing.py', 'rubbing_evidence', globals())


bind_definition('engines/purity/live_rubbing.py', 'projected_rub_geometry', globals())


bind_definition('engines/purity/live_rubbing.py', 'RubbingObserver', globals())


def to_qimage(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    return QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


class Worker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(QtGui.QImage)
    jewel_list = QtCore.pyqtSignal(list)  # ["J1. Chain / Necklace", ...] from the capture
    jewel_table = QtCore.pyqtSignal(list)  # [(id, jewel crop, rubbed, rub spot image, acid tested, done), ...]
    event = QtCore.pyqtSignal(str, str)  # message, level: "info" | "alert"
    status = QtCore.pyqtSignal(str)
    workflow = QtCore.pyqtSignal(object)
    initialization = QtCore.pyqtSignal(object)

    def __init__(self, source, roi_pts, stone_pts=None, camera=None, continuous=False, test_pts=None, rub_models=None, acid_models=None, visualization=True, prepared_models=None, calibration_size=None, grabber_factory=None):
        super().__init__()
        self.source = source
        self.gold_model_path = MODEL_PATH
        self.replay_trace = None
        self.grabber_factory = grabber_factory
        self.prepared_models = prepared_models if prepared_models is not None else {}
        self.last_processed_at = 0.
        self.initialization_key = None
        self.visualization = visualization
        self.calibration_size = calibration_size
        self.camera_scale = 1.
        self.source_geometry = None
        self.calibration_zones = dict(roi=roi_pts, stone=stone_pts, test=test_pts)
        self.camera_inference_samples = None
        self.continuous_enabled = continuous
        self.require_pickup_ownership = False
        self.recording_settings = None
        self.recording_area_points = ()
        self.recording_hand_preview = None
        self.box_sample = None
        self.simplified_gold = None
        self.registered_homes = ()
        self.registration_positions = ()
        self.gold_preview = LatestPreview(max_age=MASK_PREVIEW_SECONDS)
        self.test_roi = to_poly(test_pts)
        self.calibrated_working_zone = to_poly(test_pts)
        self.continuous_monitor = None
        self.continuous_pending_id = None
        self.continuous_target_uncertain = False
        self.continuous_cycle_id = None
        self.continuous_contact_token = None
        self.continuous_contact_since = 0.
        self.continuous_stage = dict(phase='WAIT_FOR_STONE', message='Waiting for before-stone capture.')
        self.continuous_acid = self.continuous_mask = None
        self.rub_models, self.acid_models = rub_models, acid_models
        self.running = True
        self.packet_capture_stopped = threading.Event()
        self.preserve_gold_model = False
        self.lock = threading.Lock()
        self.roi = to_poly(roi_pts)
        self.draft = []
        self.mode = "ARMING"  # ARMING -> LOCKED -> (Reset) -> ARMING
        self.camera = camera          # camera settings (Dahua ip/user/password, or USB index/resolution) or None
        self.grabber = None
        # Match overlay expiry to the accepted observation age, including inference.
        self.preview = LatestPreview(max_age=LIVE_RESULT_MAX_AGE_S,history_age=2.)
        self.flow_revision = 0
        self.flicker_meter = FlickerMeter()
        self.af_before, self.af_check_at = None, None
        self.recent = deque(maxlen=CAPTURE_MEDIAN_FRAMES)  # recent frames for the still capture
        self.arm_wait_stone = False
        self.classifier = None        # jewel type classifier (jewel_classifier.py)
        self.tracks = []
        self.stable = 0.0         # share of recent frames with exactly N jewels
        self.arm_frames = deque() # (time, bench detections) over the last AUTO_COUNT_S (auto count)
        self.arm_start = None     # when counting started (stone placed)
        self.persist_key = None   # clearly present jewel count, and since when it has not changed
        self.persist_since = 0.0
        self.model = None         # the YOLO jewel model (also used for the sharper capture pass)
        self.arm_count = 0
        self.frame_wh = None
        self.rejected = []
        self.roi_mask, self.roi_mask_key = None, None
        self.gold_observation = ([], np.empty(0))
        self.stone = None         # ONNX-only automatic stone watcher
        self.stone_drawn = None   # (x1, y1, x2, y2) of the drawn stone
        self.set_stone(stone_pts)
        self.siglip = None        # optional SigLIP2 for the appearance fingerprint
        self.rubber = None        # consumes full-frame masks without a second inference
        self.rub_ev = None        # gold on the stone in the last checked frame
        self.rubbing_now = False
        self.rub_track = None     # jewel the current rubbing is credited to
        self.rub_reference_ready = False
        self.rub_cycle_id = 0
        self.stone_cleanup_pending = False
        self.identity_training_lock = threading.Lock()
        self.identity_training_token = None
        self.identity_extractor = None
        self.identity_slic = (hasattr(cv2, 'ximgproc') and hasattr(cv2.ximgproc, 'createSuperpixelSLIC'))
        try:
            self.id_model = (IdentityMatcher(None) if self.identity_slic else
                             None if continuous else JewelIdModel())
        except Exception as e:
            self.id_model = None
            print(f"[jewel ID model] not available: {e}")
        self.focus = False        # rubbing focus: resting jewels held, jewel YOLO only every RUB_FOCUS_CHECK_S
        self.focus_resting = set()  # ids of the jewels resting on the bench during the focus
        self.focus_last_rub = self.focus_check_t = self.focus_block_until = 0.0
        self.acid_pending_id = None
        self.acid_ph_required = True  # snapshotted for each acid-test attempt
        self.acid_token = None
        self.acid_batch_id = uuid.uuid4().hex
        self.id_training_thread = None
        self.prev_dets = []       # last frame's detections with fingerprints (reused if unmoved)
        self.prev_frame, self.prev_t = None, 0.0  # for starting CSRT where the jewel was last detected
        self.experimental_configuration = ExperimentalConfiguration()
        self.resources = InferenceResources()
        self.tracking_strategy = None
        self.simplified_trigger = False
        self.without_grip = False
        self.last_performance_emit = -float('inf')

    def configure_experiments(self, configuration):
        if self.isRunning():raise RuntimeError('Experimental configuration is locked for this session')
        if not isinstance(configuration, ExperimentalConfiguration):raise TypeError('Expected ExperimentalConfiguration')
        self.experimental_configuration=configuration
        self.simplified_trigger = self.continuous_enabled and configuration.trigger_mode == SIMPLIFIED
        self.without_grip = self.continuous_enabled and configuration.trigger_mode == WITHOUT_GRIP
        self.resources = InferenceResources(configuration.resource_mode)
        self.resources.evidence_mode = configuration.evidence_mode
        self.multi_region_mode=configuration.acid_mode
        self.id_model=original_matcher(self.id_model)
        self.tracking_strategy=make_strategy(configuration)
        if self.tracking_strategy is not None and self.id_model is not None and self.id_model.ready:
            self.id_model=self.tracking_strategy.wrap(self.id_model)

    def publish_tracking_performance(self, timestamp):
        strategy=self.tracking_strategy
        if strategy is None or not strategy.profile.enabled:return
        now=time.monotonic()
        if now-self.last_performance_emit<1:return
        self.last_performance_emit=now
        monitor=self.continuous_monitor
        data=strategy.profile.snapshot(self.tracks,strategy.states,
            monitor.journal if monitor is not None else None,time.time()-timestamp)
        self.workflow.emit(dict(kind='tracking_performance',data=data))
        if monitor is not None:
            from session_evidence import atomic_json
            try:atomic_json(monitor.directory/'tracking_performance.json',data)
            except OSError as exc:self.event.emit(f'Performance diagnostics could not be saved: {exc}','info')

    def restore_current_tracking(self, error):
        if self.tracking_strategy is not None:self.tracking_strategy.fail(error)
        self.id_model=original_matcher(self.id_model)
        self.tracking_strategy=None
        data=dict(enabled=False,error=str(error),effective_tracking_mode='Current Logic',
                  requested_tracking_mode=self.experimental_configuration.tracking_mode)
        self.workflow.emit(dict(kind='tracking_performance',data=data))
        self.event.emit('Experimental tracking failed; original Current Logic restored: '+str(error),'info')
        if self.continuous_monitor is not None:
            from session_evidence import atomic_json
            try:atomic_json(self.continuous_monitor.directory/'tracking_optimization_failure.json',data)
            except OSError:pass

    def _set_source_geometry(self, size):
        if getattr(self, 'source_geometry', None) == size:
            return
        self.source_geometry = size
        self.simplified_gold = None
        self.gold_preview.clear()
        self.camera_scale = pixel_scale((size[1], size[0]))
        if self.calibration_size is None:
            return
        roi = self._native_zone(self.calibration_zones['roi'])
        self.roi = to_poly(roi)
        self.set_stone(self._native_zone(self.calibration_zones['stone']))
        self.test_roi = self.calibrated_working_zone = to_poly(self._native_zone(self.calibration_zones['test']))
        if self.rub_models is not None:
            self.rub_models.roi = self.roi
        if self.continuous_monitor is not None:
            self.continuous_monitor.models.roi = self.roi

    def _native_zone(self, points):
        if points is None or not len(points) or self.calibration_size is None or self.source_geometry is None:
            return points
        return project_points(points, self.calibration_size, self.source_geometry).tolist()

    def _camera_format(self, info):
        size = info['actual_size']
        with self.lock:
            self._set_source_geometry(size)
            zones = {name: self._native_zone(points) for name, points in self.calibration_zones.items()}
        label = f'{size[0]} × {size[1]}'
        requested = info['requested']
        warning = requested in RESOLUTIONS and RESOLUTIONS[requested] != size
        aspect_matches = size[0]*REFERENCE_SIZE[1] == size[1]*REFERENCE_SIZE[0]
        message = f'Camera source delivering {label}'
        if warning:
            message += f' (requested {requested}; camera selected a different mode)'
        if not aspect_matches:
            message += '. Source aspect ratio differs from 2K bench calibration'
        data = dict(info, message=message, matches_requested=None if not requested else not warning,
                    calibration_aspect_matches=aspect_matches, overlays=self.visualization,
                    calibration_size=self.calibration_size, native_zones=zones)
        self.event.emit(message, 'alert' if warning or not aspect_matches else 'info')
        self.workflow.emit(dict(kind='camera_format', data=data))
        if self.continuous_monitor is not None:
            from session_evidence import atomic_json
            try:
                atomic_json(self.continuous_monitor.directory/'camera_source.json', data)
            except OSError as exc:
                self.event.emit('Camera format metadata could not be saved: '+str(exc), 'info')

    # ---- called from the GUI thread ----
    def set_zone(self, kind, pts):  # kind: "roi" or "stone"
        with self.lock:
            self.flow_revision += 1
            self.box_sample = None
            self.recording_area_points = ()
            self.recording_hand_preview = None
            self._close_stone_contact()
            self.preview.clear()
            self.gold_preview.clear()
            self.simplified_gold = None
            self.invalidate_rub_reference()
            if hasattr(self, 'calibration_zones'):
                self.calibration_zones[kind] = pts
                pts = self._native_zone(pts)
            if kind == "stone":
                self.set_stone(pts)
            elif kind == "test":
                self.test_roi = to_poly(pts)
                self.calibrated_working_zone = to_poly(pts)
            else:
                setattr(self, kind, to_poly(pts))
                if kind == 'roi' and getattr(self,'rub_models',None) is not None:
                    self.rub_models.roi = self.roi
                    if self.continuous_monitor is not None:
                        self.continuous_monitor.models.roi = self.roi

    def set_recording_settings(self, settings):
        with self.lock:
            self.recording_settings = settings
            self.box_sample = None
            self.recording_hand_preview = None

    def _sample_recording_box(self, frame, ts, dets, *, fresh_detections=True):
        # Hand observations continue between the sparse gold checks in rubbing focus.
        settings = self.recording_settings
        if not settings or self.mode not in ('ARMING', 'LOCKED'):
            self.box_sample = None
            return
        tracks = [dict(id=tr.id, state=tr.state, pos=tr.pos.copy(),
                       det_seen=tr.det_seen if fresh_detections else -float('inf'),
                       in_hand=getattr(tr, 'in_hand', False),
                       mask=tr.det_mask, origin=tr.det_origin)
                  for tr in self.tracks if not tr.acid_done and not getattr(tr, 'test_captured', False)]
        self.box_sample = (frame, ts, tracks, tuple(dets))

    def _sample_simplified_gold(self, frame, ts, dets, rejected, tracking_started):
        masks = {id(det.mask) for det in dets}
        track_ids = tuple((id(track.det_mask), track.id) for track in self.tracks
                          if track.det_seen == ts and id(track.det_mask) in masks)
        visible_tracks = frozenset(jid for _, jid in track_ids)
        # Cached identity answers can guide positional tracking. Recording
        # ownership only consumes appearance actually evaluated on this image.
        appearances = tuple((det.box, det.idres) for det in dets
                            if det.idres is not None and det.id_checked_at >= tracking_started)
        return_match = self._sample_return_appearance(frame, ts, dets, tracking_started)
        if return_match is not None:
            appearances += (return_match,)
        stone_match = self._sample_transfer_appearance(frame, ts, dets, appearances)
        if stone_match is not None:
            appearances += (stone_match,)
        accepted = tuple(dets)
        pickup_tracks = tuple(dict(id=tr.id, state=tr.state, pos=tr.pos.copy(),
                                   det_seen=tr.det_seen, in_hand=getattr(tr, 'in_hand', False),
                                   mask=tr.det_mask, origin=tr.det_origin)
                              for tr in self.tracks)
        self.simplified_gold = (frame, ts, visible_tracks, accepted + tuple(rejected), appearances,
                                (accepted, track_ids), pickup_tracks)
        self.box_sample = frame, ts, (), tuple(dets)

    def _sample_transfer_appearance(self, frame, ts, dets, appearances):
        token = self.continuous_cycle_id
        if (token is None or self.continuous_tokens.get(token) != (None, self.flow_revision)
                or self.id_model is None or not self.id_model.ready
                or ts-getattr(self, 'transfer_id_checked_at', -float('inf')) < ID_RETRY_S):
            return None
        stone = self.stone_box()
        if stone is None:
            return None
        scored = {tuple(box) for box, _ in appearances}
        candidates = []
        for det in dets:
            if outside_stone(det.box, stone):
                continue
            if tuple(det.box) in scored:
                det.evidence_id_checked_at = ts
            else:
                candidates.append(det)
        det = min(candidates, key=lambda item: item.evidence_id_checked_at, default=None)
        if det is None:
            return None
        det.evidence_id_checked_at = ts
        self.transfer_id_checked_at = ts
        with self.resources.slot('identity'):
            match = self.id_model.predict(crop_box(frame, det.box))
        return det.box, match

    def _sample_return_appearance(self, frame, ts, dets, tracking_started):
        token = self.continuous_cycle_id
        mask = self.continuous_mask
        if (token is None or self.continuous_tokens.get(token) != (None, self.flow_revision)
                or not mask or mask.get('return_mark_at') is None
                or not 0 <= ts-mask['return_mark_at'] <= RETURN_WINDOW
                or self.id_model is None or not self.id_model.ready):
            return None
        stone = self.stone_box()
        eligible = [det for det in dets if self.is_stable(det, ts)
                    and det.stable_since >= self.continuous_contact_since
                    and outside_stone(det.box, stone)]
        for det in eligible:
            if det.idres is not None and det.id_checked_at >= tracking_started:
                det.evidence_id_checked_at = ts
        det = min(eligible, key=lambda item: item.evidence_id_checked_at, default=None)
        if det is None or ts-det.evidence_id_checked_at < ID_RETRY_S:
            return None
        det.evidence_id_checked_at = ts
        with self.resources.slot('identity'):
            match = self.id_model.predict(crop_box(frame, det.box))
        return det.box, match

    def invalidate_rub_reference(self, keep_cycle=False):
        self.rub_reference_ready = False
        if not keep_cycle:
            self.rub_cycle_id += 1
        self.rub_track = None
        for tr in self.tracks:
            if not tr.rubbed:
                tr.rub_time, tr.rub_last = 0., 0.
                for field in ('rub_boxes', 'rub_masks', 'rub_marks'):
                    marks = getattr(tr, field, None)
                    if marks is not None:
                        marks.clear()

    def set_stone(self, pts):
        poly = to_poly(pts)
        if poly is None:
            self.stone_drawn = None
        else:
            x, y, w, h = cv2.boundingRect(poly)
            self.stone_drawn = (x, y, x + w, y + h)

    def set_draft(self, pts):
        with self.lock:
            self.draft = [tuple(p) for p in pts]

    def arm(self):
        self.jewel_list.emit([])
        self.jewel_table.emit([])
        with self.lock:
            self.tracks, self.stable, self.mode = [], 0.0, "ARMING"
            self.registered_homes = ()
            self.registration_positions = ()
            self.stone_cleanup_pending = False
            self.invalidate_rub_reference()
            self.flow_revision += 1
            self.box_sample = None
            self.recording_area_points = ()
            self.recording_hand_preview = None
            self._close_stone_contact()
            self.preview.clear()
            self.gold_preview.clear()
            self.simplified_gold = None
            if self.rubber is not None:
                self.rubber.active = False
                self.rubber.reset()
            self.arm_frames.clear()
            self.arm_start = self.persist_key = None
            self.rub_track = None
            self.acid_pending_id = self.acid_token = None
            self.acid_batch_id = uuid.uuid4().hex

    def stop(self):
        self.running = False
        if self.continuous_monitor is not None:
            self.continuous_monitor.stop()
        if self.grabber is not None:
            self.grabber.stop()
        for watcher in (self.stone,):
            if watcher is not None:
                watcher.running = False

    def request_antiflicker(self, af):
        if self.grabber is not None:
            self.grabber.request_antiflicker(af)

    def antiflicker_applied(self, msg):
        """From the camera thread: log the read-back, then compare the measured flicker AF_CHECK_AFTER_S later."""
        self.event.emit(msg, "info")
        self.af_before = self.flicker_meter.value()
        self.flicker_meter.reset()
        self.af_check_at = time.time() + AF_CHECK_AFTER_S

    def _idle_stone_geometry(self):
        monitor = self.continuous_monitor
        return (monitor.active is None and not monitor.box_attempt_pending
                and not getattr(self, 'moving_now', True)
                and getattr(monitor, 'geometry_status', {}).get('geometry') == 'VALIDATED_CORNERS')

    # ---- worker thread ----
    def run(self):
        self.status.emit("Loading model...")
        if self.identity_slic:
            self.event.emit("Tracking: version 6 identity gallery + SLIC; preparation runs in background", "info")
        elif self.continuous_enabled:
            self.event.emit("SLIC identity matching unavailable here; run ./run_tracker_slic.sh for version 6 tracking", "info")
        try:
            with native_budget(self.resources.mode):
                model = self.model = self.prepared_models.pop('gold', None) or SharedGoldModel(self.gold_model_path)
            model.resources = self.resources
            self.event.emit(f"Jewellery: {self.gold_model_path} | OpenVINO CPU INT8, 320, {self.resources.mode}", "info")
        except Exception as e:
            self.event.emit(f"Model load failed: {e}", "alert")
            self.status.emit("Model load failed (see Events)")
            return
        # 17-10: no jewel type (bangle, chain...) any more - the ID (J1, J2...) is enough; SigLIP2 is not loaded
        stone_model = None
        try:
            with native_budget(self.resources.mode):
                stone_model = self.prepared_models.pop('stone', None) or StoneOnnxModel(STONE_MODEL_PATH)
            stone_model.resources = self.resources
            threads = 1 if self.resources.budgeted else 2
            self.event.emit(f"Stone: {STONE_MODEL_PATH} | OpenVINO CPU, 640, threads={threads}", "info")
        except Exception as e:
            self.event.emit(f"Stone INT8 OpenVINO model unavailable: {e}", "alert")
        if not self.running:
            model.close()
            return
        model.profile = self.experimental_configuration.profiling
        grabber = self.grabber = (self.grabber_factory or RTSPGrabber)(self.source, self.camera)
        grabber.on_af = self.antiflicker_applied
        grabber.on_format = self._camera_format
        grabber.lock_resolution = self.continuous_enabled
        if self.continuous_enabled:
            if stone_model is not None:
                self.rub_models.use_stone_model(stone_model, self.roi)
            directory = os.path.join(CAPTURE_DIR, 'sessions', time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
            monitor_models = copy.copy(self.rub_models)
            monitor_models.resources = self.resources
            self.continuous_monitor = ContinuousMonitor(directory, self.continuous_snapshot,
                monitor_models, self.acid_models, self.continuous_event, rub_observer=self.recorded_rub_evidence,
                require_pickup_ownership=self.require_pickup_ownership)
            self.continuous_monitor.resources = self.resources
            if model.profile:
                self.continuous_monitor.journal.resources = self.resources
            self.continuous_monitor.box_trigger.resources = self.resources
            self.continuous_monitor.multi_region_mode = getattr(self, 'multi_region_mode', 'Current Logic')
            self.continuous_monitor.set_experimental_configuration(self.experimental_configuration.manifest())
            if os.environ.get("EMBSYS_LIVE_IDENTITY") == "1":
                from engines.Jeweltracker.identity_verification.live import LiveVerification
                output = _Path(CAPTURE_DIR) / "identity-experiments" / _Path(directory).name
                self.live_identity = LiveVerification(output, self.event.emit)
                self.continuous_monitor.live_identity = self.live_identity
                self.event.emit(f"Live identity experiment enabled. Results: {output}", "info")
            grabber.on_frame = self.continuous_monitor.journal.offer
            self.continuous_monitor.start()
        grabber.start()
        try:
            self.stone = StoneWatcher(grabber, stone_model, lambda: self.roi,
                                      min_interval=.2 if self.continuous_enabled else 0.)
            from engines.purity.stone_geometry import configuration
            self.stone.max_result_age = configuration()['max_source_age_seconds']
            if self.continuous_enabled and self.resources.mode == RESOURCE_MODES[3]:
                self.stone.adaptive_idle = self._idle_stone_geometry
            self.stone.start()
            self.rubber = RubbingObserver(self.stone_box, generation_fn=lambda: self.flow_revision)
            last_ts, fps, t_prev = 0.0, 0.0, time.time()
            stream_alerted, last_status = False, 0.0
            next_gold_error = 0.

            while self.running:
                # Camera frames are immutable: only preview consumers need a copy.
                frame, ts = grabber.latest(copy_frame=False)
                now = time.time()
                if frame is None or now - ts > LIVE_RESULT_MAX_AGE_S or ts == last_ts:
                    if getattr(grabber, 'ended', False):
                        break
                    with self.lock:
                        locked = self.mode == "LOCKED"
                    if (locked and last_ts and now - last_ts > STREAM_TIMEOUT_S and not stream_alerted
                            and now > grabber.af_busy_until):
                        self.event.emit("CAMERA STREAM LOST while locked", "alert")
                        stream_alerted = True
                    if now - last_status > 1.0:
                        self.status.emit(grabber.problem or ("Connecting..." if not grabber.connected
                                                             else "Waiting for frames..."))
                        last_status = now
                    self.msleep(5)
                    continue
                if stream_alerted:
                    self.event.emit("Camera stream restored", "info")
                    stream_alerted = False
                last_ts = ts
                self.frame_wh = (frame.shape[1], frame.shape[0])
                self.recent.append(frame)
                self.flicker_meter.add(frame)

                with self.lock:
                    self._set_source_geometry(self.frame_wh)
                    revision = self.flow_revision
                    if self.tracking_strategy is not None and self.tracking_strategy.failure:
                        self.restore_current_tracking(self.tracking_strategy.failure)
                    self.ensure_roi()
                    roi = self.roi.copy()
                    captured_stone = self.stone_box()
                    contact_token = self.continuous_contact_token
                    focus = not self.simplified_trigger and self.mode == "LOCKED" and self.rub_focus(ts)
                    if self.tracking_strategy is not None and self.tracking_strategy.dynamic:
                        focus=False
                    skip = focus and ts - self.focus_check_t < RUB_FOCUS_CHECK_S  # rubbing: no jewel YOLO now
                if skip:
                    dets, rejected = [], self.rejected
                else:
                    try:
                        with self.resources.measure('gold_pipeline'):
                            dets, rejected = self.detect(model, frame, roi, captured_at=ts)
                    except StaleInference:
                        self.resources.count('expired_gold')
                        if self.tracking_strategy is not None:self.tracking_strategy.profile.add('missed')
                        continue  # no observation, never a false missing detection
                    except Exception as exc:
                        if not self.simplified_trigger:
                            raise
                        if now >= next_gold_error:
                            self.event.emit(f'Gold segmentation temporarily unavailable: {exc}', 'info')
                            next_gold_error = now + 5.
                        continue
                    if focus:
                        self.focus_check_t = ts
                with self.lock:
                    if (not self.running or revision != self.flow_revision
                            or time.time() - ts > LIVE_RESULT_MAX_AGE_S):
                        self.resources.count('discarded_tracking_result')
                        if self.tracking_strategy is not None:self.tracking_strategy.profile.add('rejected')
                        continue
                    self.rejected = rejected
                    tracking_started = time.monotonic()
                    if self.replay_trace is not None and not skip:
                        self.replay_trace('segmentation', ts, raw=self.gold_recovery_input[2],
                                          kept=[det.box for det in dets], rejected=[det.box for det in rejected])
                    track_before_contact = self.simplified_trigger and self.continuous_enabled
                    if not skip and not track_before_contact:
                        self._observe_stone_contact(frame, ts, captured_stone, revision, contact_token)
                    if self.mode == "ARMING":
                        update_started=time.perf_counter()
                        self.try_lock(dets, ts, frame)
                        if self.tracking_strategy is not None:
                            self.tracking_strategy.profile.add('tracking')
                            self.tracking_strategy.profile.latency('tracking',time.perf_counter()-update_started)
                    elif self.mode == "LOCKED" and focus:
                        update_started=time.perf_counter()
                        self.update_focus(None if skip else dets, ts, frame)
                        if self.tracking_strategy is not None:
                            try:self.tracking_strategy.prepare(self,[] if skip else dets,ts,frame)
                            except Exception as exc:self.restore_current_tracking(exc)
                            if self.tracking_strategy is not None:
                                self.tracking_strategy.profile.add('tracking')
                                self.tracking_strategy.profile.latency('tracking',time.perf_counter()-update_started)
                    elif self.mode == "LOCKED":
                        with self.resources.measure('tracking'):
                            self.update_tracks(dets, ts, frame)
                    if self.replay_trace is not None and not skip:
                        self.replay_trace('tracking', ts, matches=[(tr.id, tr.det_box) for tr in self.tracks
                                                                   if tr.det_seen == ts])
                    if track_before_contact:
                        self._observe_stone_contact(frame, ts, captured_stone, revision, contact_token)
                    if self.simplified_trigger:
                        self._sample_simplified_gold(frame, ts, dets, rejected, tracking_started)
                    elif self.recording_settings is not None and not self.without_grip:
                        self._sample_recording_box(frame, ts, dets, fresh_detections=not skip)
                    experiment = getattr(self, "live_identity", None)
                    if experiment is not None and not skip and self.mode == "LOCKED" and self.rubber is not None:
                        ev, rubbing, source_at = self.rubber.snapshot()
                        contact = ev if rubbing and source_at == ts and ev and ev.get("cycle_token") else None
                        try:
                            experiment.sample(revision, ts, frame, dets, self.tracks, captured_stone, contact)
                        except Exception as exc:
                            self.event.emit(f"Live identity sample: {exc}", "warn")
                    # Publish drawing only; the GUI supplies fresh camera pixels.
                    if self.visualization:
                        with self.resources.measure('preview_overlay'):
                            if self.simplified_trigger and dets:
                                self._publish_gold_preview(frame, dets, ts)
                            overlay = self.draw(np.zeros_like(frame), dets, ts)
                            self.preview.publish(overlay, ts,boxes=[(f'J{tr.id}',tr.det_box,tr.det_seen) for tr in self.tracks])
                    mode = self.mode
                    self.last_processed_at = ts
                    if not skip:
                        self.resources.note_frame(time.time() - ts)
                    initialization_key = (mode, tuple(tr.id for tr in self.tracks), bool(getattr(self.id_model, 'ready', False)))
                monitor=self.continuous_monitor
                if not skip and monitor is not None:
                    monitor.note_live_detection(ts,self.gold_recovery_input)
                self.publish_tracking_performance(ts)
                if initialization_key != self.initialization_key:
                    self.initialization_key = initialization_key
                    self.initialization.emit(dict(mode=mode, jewel_ids=initialization_key[1], gallery_ready=initialization_key[2], timestamp=ts))

                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
                t_prev = now
                flick = self.flicker_meter.value()
                self.status.emit(f"{mode}  |  {fps:.1f} detection FPS" + (f"  |  flicker: banding {flick[0]:.1f}%, "
                                                                f"pulsing {flick[1]:.1f}%" if flick else ""))
                if self.af_check_at and now >= self.af_check_at and flick:
                    self.af_check_at = None
                    before = self.af_before
                    self.event.emit("Anti-flicker check on the live feed: " + (
                        f"banding {before[0]:.2f}% -> {flick[0]:.2f}%, pulsing {before[1]:.2f}% -> {flick[1]:.2f}%, "
                        f"brightness {before[2]:.0f} -> {flick[2]:.0f}" if before else
                        f"banding {flick[0]:.2f}%, pulsing {flick[1]:.2f}%, brightness {flick[2]:.0f}"), "info")
        finally:
            grabber.stop()
            for watcher in (self.stone,):
                if watcher is not None:
                    watcher.running = False
            # Native OpenCV/ORT/PyTorch work must end before Python/Qt tears
            # down their objects. The GUI keeps this Worker alive until done.
            for watcher in (self.stone, grabber):
                if watcher is not None and watcher.is_alive():
                    watcher.join()
            if self.continuous_monitor is not None:
                self.continuous_monitor.stop()
            self.packet_capture_stopped.set()  # Camera/stone owners have joined; analysis can drain separately.
            if self.continuous_monitor is not None:
                self.continuous_monitor.join()
            experiment = getattr(self, "live_identity", None)
            if experiment is not None:
                experiment.stop()
            if self.id_training_thread is not None and self.id_training_thread.is_alive():
                self.id_training_thread.join()
            if not self.preserve_gold_model:
                model.close()

    def recorded_rub_evidence(self, frame, stone):
        result = self.model.predict(frame, conf=RUB_GOLD_CONF, device=DEVICE, verbose=False,
                                    _live_job='recovery')[0]
        if result.boxes is None:
            return None
        polys = result.masks.xy if result.masks is not None else ()
        return self.rub_evidence_from_observation(frame,stone,
            (polys,result.boxes.conf.cpu().numpy(),result.boxes.xyxy.cpu().numpy()))

    @staticmethod
    def rub_evidence_from_observation(frame,stone,observation):
        polys,confs,boxes = observation
        if len(polys):
            ev = rubbing_evidence(polys, confs, frame.shape, stone)
            if ev is not None:
                ox,oy=ev['origin']
                crop=frame[oy:oy+ev['mask'].shape[0],ox:ox+ev['mask'].shape[1]]
                fraction=gold_fraction(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV),ev['mask'],pixel_scale(frame.shape))
                if fraction is not None and fraction>=.35:
                    return dict(ev,kind='SEGMENTATION')
        # Boxes come from this same prediction, never a second model call.
        for box in boxes:
            x1,y1,x2,y2=map(int,box)
            ix1,iy1=max(x1,stone[0]),max(y1,stone[1])
            ix2,iy2=min(x2,stone[2]),min(y2,stone[3])
            if max(0,ix2-ix1)*max(0,iy2-iy1)/max(1,(x2-x1)*(y2-y1))<.7:
                continue
            crop=frame[max(0,iy1):iy2,max(0,ix1):ix2]
            if not crop.size:continue
            mask=np.ones(crop.shape[:2],np.uint8)
            fraction=gold_fraction(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV),mask,pixel_scale(frame.shape))
            if fraction is not None and fraction>=.35:
                return dict(box=(ix1,iy1,ix2,iy2),mask=mask,origin=(ix1,iy1),
                            c=np.array([(ix1+ix2)/2,(iy1+iy2)/2]),kind='BOUNDING_BOX')
        return None

    def _close_stone_contact(self):
        # Caller owns worker.lock. Saved per-jewel/UI evidence is left intact.
        self.continuous_contact_token = None
        self.continuous_overlap_probe = None
        self.continuous_overlap_trigger = None
        self.rub_ev, self.rubbing_now = None, False
        if self.rubber is not None:
            self.rubber.active = False
            self.rubber.reset()

    def _observe_stone_contact(self, frame, ts, captured_stone, revision, contact_token):
        # The shared jewellery prediction still serves ID tracking every frame.
        # Only its contact interpretation is gated; no extra model is loaded.
        if self.continuous_enabled:
            allowed = (self.mode == "LOCKED" and contact_token is not None
                       and contact_token == self.continuous_contact_token
                       and contact_token == self.continuous_cycle_id
                       and ts >= self.continuous_contact_since)
            if not allowed:
                self.rubber.suspend(ts)
                self.rub_ev, self.rubbing_now = None, False
                return
            # Arm evidence only from two distinct, current gold/stone overlaps.
            # Pickup tracking and the rolling recorder remain independent.
            if (not getattr(self, 'simplified_trigger', False)
                    and (getattr(self, 'without_grip', False) or getattr(self, 'recording_settings', None) is None)
                    and getattr(self,'continuous_overlap_trigger',None) is None):
                ev=(rubbing_evidence(*self.gold_observation,frame.shape,captured_stone)
                    if captured_stone is not None and revision==self.flow_revision
                    and 0<=time.time()-ts<=LIVE_RESULT_MAX_AGE_S
                    and stone_observation_matches(captured_stone,self.stone_box()) else None)
                if ev is not None:
                    sx1,sy1,sx2,sy2=map(int,captured_stone)
                    margin=max(3,int(.03*min(sx2-sx1,sy2-sy1)))
                    ox,oy=ev['origin'];mask=ev['mask']
                    x1,y1=max(0,sx1+margin-ox),max(0,sy1+margin-oy)
                    x2,y2=min(mask.shape[1],sx2-margin-ox),min(mask.shape[0],sy2-margin-oy)
                    if x2<=x1 or y2<=y1 or np.count_nonzero(mask[y1:y2,x1:x2])<max(1, RUB_MIN_MASK_PX*pixel_scale(frame.shape)**2):
                        ev=None
                previous=getattr(self,'continuous_overlap_probe',None)
                if ev is None:
                    self.continuous_overlap_probe=None
                elif previous is not None and 0<ts-previous['last']<=.5:
                    self.continuous_overlap_trigger=dict(timestamp=previous['start'],confirmed_at=ts,
                        cycle_token=contact_token,box=tuple(ev['box']),frames=2)
                elif previous is None or ts>previous['last']:
                    self.continuous_overlap_probe=dict(start=ts,last=ts)
                if getattr(self,'continuous_overlap_trigger',None) is None:
                    self.rubber.suspend(ts)
                    self.rub_ev,self.rubbing_now=None,False
                    return
            self.rubber.active = True
        else:
            self.rubber.active = (self.mode == "LOCKED" and self.acid_pending_id is None
                                  and self.rub_reference_ready)
        polys, confs = self.gold_observation
        partial, candidate = None, False
        owner = None
        if (self.simplified_trigger and contact_token is not None
                and getattr(self, 'partial_transfer_token', None) == contact_token):
            owner = self.continuous_tokens[contact_token][0]
        elif self.simplified_trigger:
            hint = getattr(self, 'partial_contact_hint', None)
            if hint is not None and hint['token'] == contact_token and 0 <= ts-hint['timestamp'] <= GOLD_MAX_AGE:
                owner, candidate = hint['jewel_id'], True
        if owner is not None:
            track = next((tr for tr in self.tracks if tr.id == owner and tr.det_seen == ts), None)
            if track is not None and track.det_mask is not None:
                partial = track.det_mask, track.det_origin
        if partial is None:
            self.rubber.observe(polys, confs, frame.shape, ts, captured_stone, revision, source_frame=frame)
        else:
            self.rubber.observe(polys, confs, frame.shape, ts, captured_stone, revision,
                                source_frame=frame, partial_mask=partial, partial_fallback=candidate)
        if self.continuous_enabled and isinstance(self.rubber.ev, dict):
            self.rubber.ev = dict(self.rubber.ev, cycle_token=contact_token)
        if self.simplified_trigger and self.continuous_enabled:
            self.update_rubbing(ts)

    def continuous_snapshot(self):
        grabber = self.grabber
        if grabber is None:
            return None
        frame, ts = grabber.latest(copy_frame=False)
        if frame is None or time.time()-ts > STREAM_TIMEOUT_S:
            return None
        with self.lock:
            settings = None if self.without_grip else getattr(self, "recording_settings", None)
            gold = self.simplified_gold
            fresh_ids = gold[2] if gold is not None else ()
            return dict(frame=frame, timestamp=ts, mode=self.mode, revision=self.flow_revision,
                gold_sample=getattr(self, 'simplified_gold', None),
                registered_homes=self.registered_homes,
                box_settings=settings, box_sample=getattr(self, "box_sample", None),
                stone=self.stone_box(), placement=self.test_roi,
                stone_observation=getattr(self.stone, 'observation', None),
                stone_error=getattr(self.stone, 'last_error', None),
                stone_working_zone=self.stone_drawn if self.stone_drawn is not None else getattr(self,'calibrated_working_zone',None),
                stone_detected=self.stone is not None and self.stone.present,
                overlap_trigger_required=settings is None and not self.simplified_trigger,
                rubbing_trigger=getattr(self,'continuous_overlap_trigger',None),
                contact=(dict(self.rub_ev, confirmed=bool(self.rubbing_now),
                              area=int(np.count_nonzero(self.rub_ev['mask'])))
                         if self.rub_ev is not None and self.rub_ev.get('frame') is not None else None),
                rubbing=bool(self.rubbing_now and self.rubber is not None and 0 <= ts-self.rubber.ts < RUB_GAP_S), bench_moving=bool(getattr(self, 'moving_now', False)),
                tracks=[dict(id=tr.id, state=tr.state, spot=tr.spot, det_seen=tr.det_seen,
                    pos=tr.pos.copy(), box=np.asarray(tr.det_box).copy(), in_hand=getattr(tr, 'in_hand', False),
                    thumb=getattr(tr, 'thumb', None),
                    fresh_gold=tr.id in fresh_ids,
                    acid_done=tr.acid_done or getattr(tr, 'test_captured', False)) for tr in self.tracks])

    def continuous_event(self, kind, **payload):
        if kind in ('status', 'report', 'residue', 'storage', 'hand_model','activity_status','reaction_classification'):
            if kind == 'storage':
                self.event.emit(payload['message'], 'warn' if payload.get('status') in ('FAILED','REVIEW_REQUIRED') else 'info')
            self.workflow.emit(dict(kind=kind, **payload))
            return
        if payload.get('revision') is not None and payload['revision']!=self.flow_revision:
            return
        with self.lock:
            tr = next((tr for tr in self.tracks if tr.id == payload.get('jewel_id')), None)
            if kind == 'hand_preview':
                self.recording_hand_preview = payload['preview']
                return
            elif kind == 'camera_alignment_changed':
                self.uncertain_ids=set(getattr(self,'uncertain_ids',set())) | {track.id for track in self.tracks}
                self.event.emit(payload['message'],'info')
            elif kind == 'clearance_advisory':
                self.event.emit(payload['message'],'info')
            elif kind == 'recording_area':
                self.recording_area_points = payload['points']
                self.recording_area_provisional = payload.get('provisional',False)
            elif kind == 'placement':
                self.test_roi = np.asarray(payload['roi'], np.int32)
            elif kind == 'begin':
                if not hasattr(self,'continuous_tokens'): self.continuous_tokens={}
                if payload['token'] in self.continuous_tokens:
                    return  # duplicate/late begin cannot reopen a closed cycle
                self.continuous_tokens[payload['token']]=(payload['jewel_id'],self.flow_revision)
                self.continuous_pending_id = payload['jewel_id']
                self.continuous_cycle_id = payload['token']
                self.continuous_latest_token=payload['token']
                self.continuous_stage = dict(phase='PICKUP', token=payload['token'],
                                             jewel_id=payload['jewel_id'])
                self._close_stone_contact()
                self.continuous_contact_token = payload['token']
                self.continuous_contact_since = payload.get('timestamp', 0.)
                self.continuous_acid = self.continuous_mask = None
                if tr is not None:
                    tr.continuous_token = payload['token']
                    tr.acid_result = dict(prediction=None, rubbing_status='Recording', record_path='')
                    tr.pickup_fallback_img = payload.get('pickup_photo')
                    tr.rub_fallback_img = None
                    tr.new_rub_img = None
                    tr.rub_img = None
            elif kind == 'identity_confirmed':
                token = payload['token']
                if (token != self.continuous_cycle_id or tr is None
                        or getattr(self, 'continuous_tokens', {}).get(token) != (None, self.flow_revision)):
                    return
                self.continuous_tokens[token] = (tr.id, self.flow_revision)
                if payload.get('transfer_kind') == 'PARTIAL_TRANSFER':
                    self.partial_transfer_token = token
                self.continuous_pending_id = tr.id
                tr.continuous_token = token
                # Recovery can correct a provisional row's owner. Move only
                # this cycle's evidence; never leave the old row recording.
                previous = next((other for other in self.tracks
                                 if (getattr(other, 'provisional_recording', None) or {}).get('cycle_id') == token), tr)
                linked = getattr(previous, 'provisional_recording', None)
                if linked is not None and linked.get('cycle_id') == token:
                    tr.acid_result = dict(linked, jewel_id=tr.id,
                                         recording_assignment='CONFIRMED', recording_candidate_id=None)
                    if getattr(previous, 'provisional_rub_img', None) is not None:
                        tr.rub_img = previous.provisional_rub_img
                    tr.pickup_fallback_img = getattr(previous,'pickup_fallback_img',None)
                    tr.rub_fallback_img = getattr(previous,'rub_fallback_img',None)
                    if getattr(previous, 'provisional_acid_crop', None) is not None:
                        tr.acid_crop = previous.provisional_acid_crop
                    previous.provisional_recording = None
                    previous.provisional_rub_img = previous.provisional_acid_crop = None
                    if previous is not tr:
                        previous.pickup_fallback_img = previous.rub_fallback_img = previous.new_rub_img = None
                if getattr(self, 'continuous_stage', None):
                    self.continuous_stage.update(jewel_id=tr.id, recording_assignment='CONFIRMED',
                                                 recording_candidate_id=None)
                self.event.emit(f'J{tr.id}: identity confirmed; continuing the same recording.', 'info')
            elif kind == 'identity_disputed':
                token = payload['token']
                if tr is None or self.continuous_tokens.get(token) != (tr.id, self.flow_revision):
                    return
                self.continuous_tokens[token] = (None, self.flow_revision)
                if getattr(tr, 'continuous_token', None) == token:
                    tr.continuous_token = None
                    if (tr.acid_result or {}).get('cycle_id', token) == token:
                        tr.acid_result = None
                if token == self.continuous_cycle_id:
                    self.continuous_pending_id = None
                self.event.emit('Conflicting jewel evidence. The recording requires identity review.', 'info')
            elif kind == 'identity_recovered':
                token = payload['token']
                if tr is None or self.continuous_tokens.get(token) != (None, self.flow_revision):
                    return
                self.continuous_tokens[token] = (tr.id, self.flow_revision)
                tr.continuous_token = token
                tr.test_captured = True
            elif kind == 'partial_contact_candidate':
                if payload['token'] == self.continuous_cycle_id:
                    self.partial_contact_hint = payload
            elif kind == 'contact_gate':
                if payload.get('token') != self.continuous_cycle_id:
                    return
                if not payload.get('open', False):
                    self._close_stone_contact()
            elif kind == 'phase':
                if payload.get('token') != self.continuous_cycle_id:
                    return
                self.continuous_stage = dict(payload)
                phase=payload.get('phase')
                if (phase in ('REACTION','PROCESSING','DONE','INCOMPLETE') or
                        not payload.get('departure_required') and phase in ('MASK_CHECK','BASELINE','WAIT_FOR_ACID','ACID_CANDIDATE')):
                    self._close_stone_contact()
            elif kind == 'reference':
                if self.continuous_cycle_id is None:
                    self.continuous_mask = self.continuous_acid = None
            elif kind == 'contact':
                if (payload['token'] != self.continuous_cycle_id
                        or payload['token'] != self.continuous_contact_token):
                    return
                if tr is not None:
                    tr.rub_img=payload['photo']
                    tr.rub_contact_img=payload['photo']
                    tr.rub_contact_timestamp=payload['timestamp']
            elif kind == 'rub_photo':
                if payload['token'] != self.continuous_cycle_id:
                    return
                if tr is not None:
                    tr.rub_fallback_img = payload['photo']
                    if tr.acid_result is not None:
                        tr.acid_result['rub_photo_source'] = payload.get('source')
            elif kind in ('mask', 'target'):
                if payload['token'] != self.continuous_cycle_id:
                    return
                self.continuous_target_uncertain = payload.get('uncertain', False)
                if payload.get('mask') is not None:
                    mark_at = payload.get('timestamp') if kind == 'mask' else (self.continuous_mask or {}).get('return_mark_at')
                    self.continuous_mask = dict(mask=payload.get('display_mask',payload['mask']), stone=payload['stone'],
                                                return_mark_at=mark_at)
                    if tr is not None:
                        tr.acid_roi_mask, tr.acid_roi_stone = payload['mask'], payload['stone']
                if kind == 'mask':
                    if not payload.get('nonblocking_reference'):self._close_stone_contact()
                    if tr is not None:
                        tr.new_rub_img = payload['photo']
            elif kind == 'clear_mask':
                if payload['token'] != self.continuous_cycle_id:
                    return
                self.continuous_mask = None
                if tr is not None:
                    tr.acid_roi_mask = tr.acid_roi_stone = None
                    tr.new_rub_img = None
                self.continuous_target_uncertain = True
            elif kind in ('acid_detection', 'acid_area', 'mask_decision', 'baseline'):
                if payload['token'] != self.continuous_cycle_id:
                    return
                if kind in ('acid_detection', 'acid_area'):
                    self.continuous_acid = dict(payload)
                elif kind == 'baseline':
                    if not payload.get('nonblocking_reference'):self._close_stone_contact()
                    if tr is not None:
                        tr.acid_crop = payload['photo']
            elif kind == 'captured':
                if payload['token'] != self.continuous_cycle_id:
                    return
                self._close_stone_contact()
                if tr is not None and not payload.get('continuation'):
                    tr.test_captured = True
                self.continuous_pending_id = self.continuous_cycle_id = None
            elif kind == 'result':
                record = payload['record']
                if record.get('revision') is not None and record['revision']!=self.flow_revision:
                    return
                if record.get('cycle_id') is not None:
                    expected=getattr(self,'continuous_tokens',{}).get(record['cycle_id'])
                    if expected != (record['jewel_id'],self.flow_revision): return
                tr = next((tr for tr in self.tracks if tr.id == record['jewel_id']), None)
                if tr is not None and (record.get('cycle_id') is None
                                       or getattr(tr,'continuous_token',None) == record['cycle_id']):
                    tr.acid_result = record
                    tr.acid_done = record.get('capture_complete', False)
                    tr.done = tr.acid_done and record.get('prediction') is not None
                    tr.rubbed = record['rubbing_status'] in ('CONFIRMED_LIVE','RUBBING_RECOVERED_FROM_CLIP')
                    if record.get('mask_image'):
                        tr.new_rub_img = cv2.imread(record['mask_image'])
                    else:
                        tr.new_rub_img = None
                    if record.get('rub_image'):
                        tr.rub_img=cv2.imread(record['rub_image'])
                    if record.get('acid_image'):
                        tr.acid_crop = cv2.imread(record['acid_image'])
                    tr.rub_fallback_img = cv2.imread(record['clear_stone_image']) if record.get('clear_stone_image') else None
                    if getattr(tr,'pickup_fallback_img',None) is None and record.get('pickup_image'):
                        tr.pickup_fallback_img=cv2.imread(record['pickup_image'])
                self.event.emit(('J'+str(record['jewel_id']) if record['jewel_id'] is not None else 'Unassigned jewel')
                                + ': '+material_result_text(record,prediction_text).replace('\n','; ')+'. Evidence saved to PDF.'
                                + (' '+record['prediction']['invalid_reason'] if record.get('prediction') and record['prediction'].get('invalid_reason') else '')
                                + (' WARNING: acid and new rubbing are at different locations.' if record.get('acid_target_status') == 'ACID_AT_DIFFERENT_LOCATION' else '')
                                + (' WARNING: new rubbing overlaps previous acid.' if record.get('rub_previous_acid_overlap', 0) > 0 else '')
                                + (' WARNING: jewel association is unverified after another jewel was handled.' if record.get('acid_jewel_association') == 'UNVERIFIED_MULTIPLE_JEWELS' else ''), 'info')
            if not getattr(self, 'simplified_trigger', False):
                self._update_provisional_recording(kind, payload)
            self._update_unassigned_recording(kind, payload)
            payload['completed'] = [tr.id for tr in self.tracks if tr.done]
            if kind not in ('target', 'phase', 'acid_detection', 'acid_area', 'reference', 'contact'):
                self.emit_jewel_table()
        if kind != 'target':
            if not getattr(self, 'visualization', True):
                payload = {key: value for key, value in payload.items()
                           if key not in ('photo', 'pickup_photo', 'mask', 'display_mask')}
            self.workflow.emit(dict(kind=kind, **payload))

    def _update_provisional_recording(self, kind, payload):
        """Attach candidate evidence to a row without changing tracking/test ownership."""
        result = payload.get('record')
        assignment = recording_assignment(result) if result is not None else payload
        if assignment.get('recording_assignment') != 'PROVISIONAL':
            return
        candidate = assignment.get('recording_candidate_id')
        tr = next((tr for tr in self.tracks if tr.id == candidate), None)
        if tr is None:
            return
        token = result.get('cycle_id') if result is not None else payload.get('token')
        if kind == 'begin':
            tr.provisional_recording = dict(jewel_id=None, cycle_id=token,
                recording_candidate_id=candidate, recording_assignment='PROVISIONAL',
                prediction=None, rubbing_status='Recording', record_path='', recording_live=True)
            tr.provisional_rub_img = tr.provisional_acid_crop = None
            tr.pickup_fallback_img = payload.get('pickup_photo')
            tr.rub_fallback_img = None
            tr.new_rub_img = None
        linked = getattr(tr, 'provisional_recording', None)
        if linked is None or linked.get('cycle_id') != token:
            return
        if kind == 'contact':
            tr.provisional_rub_img = payload['photo']
            linked['rubbing_status'] = 'CONFIRMED_LIVE' if payload.get('confirmed') else 'CONTACT_VISIBLE'
        elif kind == 'baseline':
            tr.provisional_acid_crop = payload['photo']
        elif kind == 'rub_photo':
            tr.rub_fallback_img = payload['photo']
            linked['rub_photo_source'] = payload.get('source')
        elif kind == 'mask':
            tr.new_rub_img = payload['photo']
        elif kind == 'clear_mask':
            tr.new_rub_img = None
        elif kind == 'captured':
            linked['recording_live'] = False
        elif kind == 'result':
            tr.provisional_recording = dict(result, **recording_assignment(result), recording_live=False)
            if result.get('rub_image'):
                tr.provisional_rub_img = cv2.imread(result['rub_image'])
            if result.get('acid_image'):
                tr.provisional_acid_crop = cv2.imread(result['acid_image'])
            tr.rub_fallback_img = cv2.imread(result['clear_stone_image']) if result.get('clear_stone_image') else None
            if result.get('mask_image'):
                tr.new_rub_img = cv2.imread(result['mask_image'])

    def _update_unassigned_recording(self, kind, payload):
        """Keep a grip photo visible even when there is no jewel track to own a row."""
        if not hasattr(self,'unassigned_recordings'):
            self.unassigned_recordings={}
        result=payload.get('record')
        token=result.get('cycle_id') if result is not None else payload.get('token')
        if kind=='identity_confirmed':
            row=self.unassigned_recordings.pop(token,None)
            owner=next((tr for tr in self.tracks if tr.id==payload.get('jewel_id')),None)
            if row is not None and owner is not None:
                owner.pickup_fallback_img=row['thumb']
                if owner.acid_result is None:
                    owner.acid_result=dict(row['record'],jewel_id=owner.id,recording_assignment='CONFIRMED',
                                           recording_candidate_id=None)
                if row['record'].get('rub_photo_source')=='VERIFIED_MASK':owner.new_rub_img=row['rub']
                else:owner.rub_fallback_img=row['rub']
                if row['acid'] is not None:
                    owner.acid_crop = row['acid']
            return
        if kind=='begin' and payload.get('recording_assignment')=='UNASSIGNED':
            self.unassigned_recordings[token]=dict(record=dict(jewel_id=None,cycle_id=token,
                revision=self.flow_revision,recording_assignment='UNASSIGNED',rubbing_status='Recording'),
                thumb=payload.get('pickup_photo'),rub=None,acid=None,pending=True)
        row=self.unassigned_recordings.get(token)
        if row is None:return
        if kind == 'identity_candidates':
            row['record'].update({key: payload[key] for key in (
                'recording_assignment', 'recording_candidate_id', 'recording_candidate_ids')})
        if kind in ('contact','rub_photo','mask'):
            row['rub']=payload['photo']
            row['record']['rub_photo_source']=('CONTACT_PHOTO' if kind=='contact' else
                                               payload.get('source') if kind=='rub_photo' else 'VERIFIED_MASK')
        elif kind == 'baseline':
            row['acid'] = payload.get('photo')
        elif kind=='clear_mask':
            row['rub']=None
            row['record']['rub_photo_source']=None
        elif kind=='captured':row['pending']=False
        elif kind=='result':
            row['record']=dict(result);row['pending']=False
            mark, _, _, _ = rubbed_mark(result)
            contact, _, _, _ = rubbing_contact(result)
            path=mark or contact
            row['rub']=cv2.imread(path) if path else None
            if result.get('acid_image'):row['acid']=cv2.imread(result['acid_image'])

    def detect(self, model, frame, roi, imgsz=None, captured_at=None):
        """One unmodified full-frame prediction; ROI filtering happens afterward.

        Raw model polygons are shared with stone masking before bench-only
        colour/skin filtering. Returns the usual (kept, rejected) bench lists.
        """
        h, w = frame.shape[:2]
        key = roi.tobytes() + bytes(str((w, h)), 'ascii')
        if self.roi_mask_key != key:
            self.roi_mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(self.roi_mask, [roi.astype(np.int32)], 255)
            margin = max(1, round(OUTSIDE_MARGIN_PX*pixel_scale(frame.shape)))
            self.roi_mask = cv2.dilate(self.roi_mask, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
            self.roi_mask_key = key
            bx, by, bw, bh = cv2.boundingRect(roi)
            if bx < 0 or by < 0 or bx + bw > w or by + bh > h:
                self.event.emit(f"The ROI reaches outside this camera's {w}x{h} image: redraw it", "info")
        started=time.perf_counter()
        r = model.predict(frame, conf=CONF, imgsz=IMGSZ, device=DEVICE, verbose=False,
                          _live_job='bench', _captured_at=captured_at)[0]
        if getattr(self, 'camera_inference_samples', None) is not None and captured_at is not None:
            self.camera_inference_samples.append((time.monotonic(), time.perf_counter()-started))
        if self.tracking_strategy is not None:
            self.tracking_strategy.profile.add('gold')
            self.tracking_strategy.profile.latency('gold',time.perf_counter()-started)
        kept, rejected = [], []
        self.gold_observation = ([], np.empty(0))
        self.gold_recovery_input = ((),np.empty(0),np.empty((0,4)))
        if r.boxes is None or len(r.boxes) == 0:
            return kept, rejected
        confs = r.boxes.conf.cpu().numpy()
        polys = r.masks.xy if r.masks is not None else [None] * len(confs)
        self.gold_observation = (polys, confs)
        boxes=r.boxes.xyxy.cpu().numpy()
        self.gold_recovery_input = (tuple(poly for poly in polys if poly is not None) if r.masks is not None else (),
                                    confs,boxes)
        for b, cf, poly in zip(boxes, confs, polys):
            x1, y1, x2, y2 = np.clip(b, (0, 0, 0, 0), (w, h, w, h)).astype(int)
            if x2 <= x1 or y2 <= y1:
                continue
            if getattr(self, 'simplified_trigger', False) and (poly is None or len(poly) < 3):
                continue
            mask = self.roi_mask[y1:y2, x1:x2].copy()
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            area = max(float((b[2] - b[0]) * (b[3] - b[1])), 1.)
            if poly is not None and len(poly) >= 3:
                shape = np.zeros_like(mask)
                cv2.fillPoly(shape, [(poly - (x1, y1)).astype(np.int32)], 255)
                mask &= shape
                m = cv2.moments(poly.astype(np.float32))
                if m['m00'] > pixel_scale(frame.shape)**2:
                    c = np.array([m['m10'] / m['m00'], m['m01'] / m['m00']])
                    area = m['m00']
            gold = gold_fraction(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV), mask, pixel_scale(frame.shape))
            det = Det(np.array([x1, y1, x2, y2]), c, float(area), float(cf), gold or 0., mask, (x1, y1))
            (kept if gold is not None and gold >= GOLD_MIN_FRAC else rejected).append(det)
        if self.tracking_strategy is not None:self.tracking_strategy.profile.add('rejected',len(rejected))
        return merge_pieces(kept, pixel_scale(frame.shape)), rejected

    def ensure_roi(self):
        if self.roi is None and self.frame_wh:  # no ROI drawn -> whole frame
            w, h = self.frame_wh
            self.roi = to_poly([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            self.event.emit("No ROI drawn: using the whole frame", "info")

    def roi_dist(self, p):
        # >0 inside (distance to edge), <0 outside
        self.ensure_roi()  # zones cleared from the GUI while a frame was being processed -> whole frame
        if self.roi is None:
            return 1e9
        return cv2.pointPolygonTest(self.roi, (float(p[0]), float(p[1])), True)

    def stone_box(self):
        """Where the stone is: found automatically (it may be moved), else the drawn stone."""
        monitor = getattr(self, 'continuous_monitor', None)
        manager = getattr(monitor, 'geometry_manager', None)
        if manager is not None and isinstance(manager.geometry,dict):
            return tuple(manager.geometry['bbox'])
        if self.stone is not None and self.stone.bbox is not None:
            return self.stone.bbox
        return self.stone_drawn

    def on_stone(self, p, margin=STONE_MARGIN_PX):
        margin *= getattr(self, 'camera_scale', 1.)
        b = self.stone_box()
        return b is not None and b[0] - margin <= p[0] <= b[2] + margin and b[1] - margin <= p[1] <= b[3] + margin

    def stone_present(self, frame):
        """Is the touchstone on the bench (found within STONE_PRESENT_S)? A drawn stone is only used when
        it can't be found automatically: then it counts when its area is partly dark."""
        if self.stone is not None and self.stone.present:
            return True
        monitor = getattr(self, 'continuous_monitor', None)
        manager = getattr(monitor, 'geometry_manager', None)
        if manager is not None and isinstance(manager.geometry,dict):
            return True  # Historical model localization; visibility remains independent.
        if self.stone_drawn is None or frame is None:
            return False
        x1, y1, x2, y2 = self.stone_drawn
        v = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)[:, :, 2]
        return v.size > 0 and float(np.mean(v < STONE_DARK_V)) >= STONE_PRESENT_RATIO

    def try_lock(self, dets, t, frame=None):
        """No count is entered: once the touchstone is placed, the jewels detected on the bench (steady for
        CAPTURE_STEADY_S) are the total, captured and locked as J1..JN."""
        # jewels are laid out on the bench; anything on the touchstone (rub marks) is not counted
        start = [d for d in dets if self.roi_dist(d.c) > 0 and not self.on_stone(d.c, margin=0)]
        self.arm_wait_stone = not self.stone_present(frame)
        if self.arm_wait_stone:  # count only once the stone is placed
            self.arm_count = len(start)
            self.arm_frames.clear()
            self.arm_start = self.persist_key = None
            self.stable = 0.0
            return
        # the jewels present over the last AUTO_COUNT_S, not one frame: a tiny piece may blink out of the
        # frame that happens to be captured
        if self.arm_start is None:
            if not start:
                self.arm_count = 0
                return
            self.arm_start = t
        simplified = getattr(self, 'simplified_trigger', False)
        if simplified and frame is not None:
            crops = {id(det): (crop_box(frame, det.box).copy(), registered_home(det)) for det in start}
            self.arm_frames.append((t, start, crops))
        else:
            self.arm_frames.append((t, start))
        count_window = REGISTRATION_WINDOW_S if simplified else AUTO_COUNT_S
        while t - self.arm_frames[0][0] > count_window:
            self.arm_frames.popleft()
        seen, strong = self.persistent_jewels()
        self.arm_count = len(seen)
        positions_changed = False
        if simplified:
            positions = tuple(sorted(tuple(det.box) for det in seen))
            positions_changed = len(positions) != len(self.registration_positions) or any(
                box_iou(old, new) < CLUSTER_IOU for old, new in zip(self.registration_positions, positions))
            if positions_changed:
                self.registration_positions = positions
        if strong != self.persist_key or positions_changed:
            self.persist_key, self.persist_since = strong, t
        filled = min(1.0, (t - self.arm_start) / count_window)
        steady_window = REGISTRATION_STEADY_S if simplified else CAPTURE_STEADY_S
        steady = min(1.0, (t - self.persist_since) / steady_window)
        self.stable = min(filled, steady)
        deadline = self.continuous_enabled and not simplified and t-self.arm_start >= 1.8
        if frame is None or not seen or (self.stable < 1.0 and not deadline):
            return
        if self.continuous_enabled and not simplified:
            # Include a newly laid jewel visible now, even if it has not occupied
            # 30% of the counting history. Never wait for a sharper second pass.
            seen = list(seen)
            for det in start:
                if not any(np.linalg.norm(det.c-old.c) <= (CLUSTER_PX*getattr(self,'camera_scale',1.)) or box_iou(det.box, old.box) >= CLUSTER_IOU for old in seen):
                    seen.append(det)
        jewels = self.capture(frame if self.continuous_enabled else self.still_frame(frame), seen)
        if not jewels:
            self.arm_frames.clear()
            self.arm_start = self.persist_key = None
            return
        if simplified:
            homes = {key: crop for sample in self.arm_frames if len(sample) == 3
                     for key, crop in sample[2].items()}
            for det, item, _, _ in jewels:
                if id(det) in homes:
                    item['thumb'], item['registered_home'] = homes[id(det)]
        self.lock_jewels(jewels, t, frame)
        if self.continuous_enabled:
            self.event.emit(f"Initial IDs/crops ready after {time.time()-self.arm_start:.2f} s", "info")

    def lock_jewels(self, jewels, t, frame=None):
        """jewels: [(det, item, label, confidence)] from the capture -> tracks J1..JN with their locked type."""
        self.tracks = [Track(i + 1, d, t) for i, (d, *_) in enumerate(jewels)]
        trace = getattr(self, 'replay_trace', None)
        if trace is not None:
            trace('registration', t, references=[(track.id, track.det_box) for track in self.tracks])
        for tr, (d, item, _, _) in zip(self.tracks, jewels):
            # the jewel as captured, shown in the status table
            tr.thumb = (item or {}).get("thumb")
            if tr.thumb is None and frame is not None:
                tr.thumb = crop_box(frame, d.box).copy()
        experiment = getattr(self, "live_identity", None)
        if experiment is not None and frame is not None:
            from engines.Jeweltracker.identity_verification.live import detection
            try:
                references = {f"J{tr.id}": detection(frame, d, f"d{tr.id}", f"J{tr.id}", tr.thumb)
                              for tr, (d, *_rest) in zip(self.tracks, jewels)}
                experiment.register(self.flow_revision, t, references if all(references.values()) else {})
            except Exception as exc:
                self.event.emit(f"Live identity registration: {exc}", "warn")
        if frame is not None and self.id_model is not None:
            self.learn_ids(frame)
        if getattr(self, 'simplified_trigger', False):
            self.registered_homes = tuple((jid, item['registered_home'])
                for jid, (_, item, _, _) in enumerate(jewels, 1)
                if item.get('registered_home') is not None)
            self.arm_frames.clear()
        self.mode = "LOCKED"
        if self.continuous_enabled:
            self.rub_reference_ready = True
        self.event.emit(f"Locked {len(jewels)} jewel(s)", "info")
        self.emit_jewel_list()
        if self.rubber is not None and self.stone_box() is None:
            self.event.emit("Touchstone not found yet: rubbing can't be checked", "info")

    def learn_ids(self, frame):
        """Build the version 6 gallery in the background; publish only to its own batch."""
        simplified = getattr(self, 'simplified_trigger', False)
        crops = {tr.id: tr.thumb if simplified and getattr(tr, 'thumb', None) is not None
                 else crop_box(frame, tr.box).copy() for tr in self.tracks}
        negatives = self.negative_crops(frame)
        revision = self.flow_revision
        token = object()
        self.identity_training_token = token
        if self.tracking_strategy is not None:
            self.tracking_strategy.cache.clear();self.tracking_strategy.previous.clear();self.tracking_strategy.states.clear()
        self.id_model.ready = False
        slic = self.identity_slic
        old_model = self.id_model

        def train():
            t0 = time.time()
            try:
                with self.identity_training_lock:
                    if self.identity_training_token is not token or self.flow_revision != revision:
                        return
                    if slic:
                        if self.identity_extractor is None:
                            with native_budget(self.resources.mode):
                                self.identity_extractor = JewelIdModel()
                        self.identity_extractor.resources = self.resources
                        candidate = IdentityMatcher(self.identity_extractor)
                    else:
                        candidate = old_model
                    from shared.inference.resources import identity_training_context
                    with identity_training_context(), self.resources.measure('identity_training_total'):
                        acc = candidate.train(crops, negatives)
                    with self.lock:
                        if (self.identity_training_token is not token or self.flow_revision != revision
                                or not self.running or [tr.id for tr in self.tracks] != sorted(crops)):
                            return
                        self.id_model = self.tracking_strategy.wrap(candidate) if self.tracking_strategy else candidate
                        self.prev_stable = []
                        for det in self.prev_dets:
                            det.idres, det.sig = None, None
                    details = (f"SLIC + identity gallery, {candidate.check_answered:.0%} self-check answered"
                               if slic else "ResNet18")
                    self.event.emit(f"Jewel IDs learned ({details}, {len(crops)} jewels, "
                                    f"{time.time()-t0:.1f} s, self-check {acc:.0%})", "info")
            except Exception as exc:
                if self.identity_training_token is token and self.flow_revision == revision:
                    self.event.emit(f"Jewel identity gallery unavailable: {exc}", "alert")
        self.id_training_thread = threading.Thread(target=train, name='jewel-identity-gallery', daemon=True)
        self.id_training_thread.start()

    def negative_crops(self, frame, n=ID_NEG_SAMPLES):
        """Bench and stone (rub marks) crops of jewel-like sizes: the "not a jewel" class."""
        rng = np.random.default_rng(1)
        x0, y0, w, h = cv2.boundingRect(self.roi)
        fh, fw = frame.shape[:2]
        sizes = [(b[2] - b[0], b[3] - b[1]) for b in (tr.box for tr in self.tracks)] or [(150, 150)]
        stone = self.stone_box()
        out, tries = [], 0
        while len(out) < n and tries < 40 * n:
            tries += 1
            bw, bh = sizes[rng.integers(len(sizes))]
            s = rng.uniform(0.5, 1.2)
            bw, bh = max(24, int(bw * s)), max(24, int(bh * s))
            if stone is not None and len(out) < n // 3:  # a third on the stone, where rub marks are
                cx, cy = rng.uniform(stone[0], stone[2]), rng.uniform(stone[1], stone[3])
            else:
                cx, cy = rng.uniform(x0, x0 + w), rng.uniform(y0, y0 + h)
            box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
            if box[0] < 0 or box[1] < 0 or box[2] > fw or box[3] > fh:
                continue
            if any(box_iou(box, tr.box) > 0.0 for tr in self.tracks):
                continue
            out.append(crop_box(frame, box, pad=0).copy())
        return out

    def identify(self, frame, d):
        """Cache confirmed IDs; retry unresolved crops at a bounded rate."""
        now = getattr(self,'identity_observation_clock',time.monotonic)()
        if self.tracking_strategy is not None:self.tracking_strategy.context(d)
        if (d.idres is None or (d.idres[0] is None
                and now-getattr(d, 'id_checked_at', -float('inf')) >= ID_RETRY_S)):
            crop = crop_box(frame, d.box)
            with self.resources.slot('identity'):
                if isinstance(self.id_model, IdentityMatcher) and d.sig is not None:
                    d.idres = self.id_model.predict(crop, signature_scores=d.sig)
                else:
                    d.idres = self.id_model.predict(crop)
            d.id_checked_at = now
        return d.idres

    def emit_jewel_list(self):
        self.jewel_list.emit([f"J{tr.id}" for tr in sorted(self.tracks, key=lambda x: x.id)])
        self.emit_jewel_table()

    def emit_jewel_table(self):
        """Status table: updated when a jewel is locked, renamed, rubbed, acid tested or DONE."""
        if not getattr(self, 'visualization', True):
            return
        rows=[]
        candidate_rows = {}
        linked_tokens = set()
        if getattr(self, 'simplified_trigger', False):
            for token, row in getattr(self, 'unassigned_recordings', {}).items():
                record = row['record']
                if record.get('revision') == self.flow_revision and record.get('recording_assignment') == 'PROVISIONAL':
                    jid = record.get('recording_candidate_id')
                    previous = candidate_rows.get(jid)
                    if previous is None or row['pending'] or not previous[1]['pending']:
                        candidate_rows[jid] = (token, row)
        for tr in sorted(self.tracks, key=lambda x: x.id):
            provisional = getattr(tr, 'provisional_recording', None) if tr.acid_result is None else None
            valid=lambda image: image is not None and image.size>0
            thumb=getattr(tr,'thumb',None)
            thumb_source='JEWEL_CROP' if valid(thumb) else 'GRIP_TRIGGER_FALLBACK'
            if not valid(thumb):thumb=getattr(tr,'pickup_fallback_img',None)
            if tr.acid_result is None and provisional is None and tr.id in candidate_rows:
                token, row = candidate_rows[tr.id]
                linked_tokens.add(token)
                record = dict(row['record'], jewel_photo_source=thumb_source)
                rows.append((tr.id, thumb if valid(thumb) else row['thumb'], False, row['rub'],
                             False, False, record, row['pending'], row['acid']))
                continue
            rub=getattr(tr,'new_rub_img',None)
            rub_source='VERIFIED_MASK'
            if not valid(rub):
                rub=getattr(tr,'rub_fallback_img',None)
                rub_source='CLEAR_STONE_FALLBACK'
            if not valid(rub):
                rub=getattr(tr,'provisional_rub_img' if provisional else 'rub_img',None)
                rub_source='CONTACT_PHOTO'
            record=provisional if provisional else tr.acid_result
            if record is not None:
                if record.get('finished') is not None:
                    mark, _, mark_note, mark_verified = rubbed_mark(record)
                    contact, _, contact_note, contact_verified = rubbing_contact(record)
                    if mark:
                        rub = getattr(tr, 'new_rub_img' if mark_verified else 'rub_fallback_img', None)
                    elif contact:
                        rub = getattr(tr, ('provisional_rub_img' if provisional else 'rub_img')
                                      if contact_verified else 'pickup_fallback_img', None)
                    else:
                        rub = None
                    record=dict(record, rubbing_display_label=mark_note if mark else contact_note)
                    rub_source=('VERIFIED_MASK' if mark_verified else 'CLEAR_STONE_FALLBACK') if mark else (
                        'CONTACT_PHOTO' if contact_verified else 'GRIP_TRIGGER_FALLBACK')
                record=dict(record,jewel_photo_source=thumb_source,rub_photo_source=rub_source)
            if provisional:
                rows.append((tr.id,thumb,False,rub,
                    False,False,record,provisional.get('recording_live',False),getattr(tr,'provisional_acid_crop',None)))
            else:
                rows.append((tr.id,thumb,tr.rubbed,rub,
                    tr.acid_done,tr.done,record,tr.id in (self.acid_pending_id,self.continuous_pending_id),getattr(tr,'acid_crop',None)))
        for token, row in getattr(self,'unassigned_recordings',{}).items():
            if token in linked_tokens or row['record'].get('revision')!=self.flow_revision:continue
            rows.append((None,row['thumb'],False,row['rub'],False,False,row['record'],row['pending'],row['acid']))
        self.jewel_table.emit(rows)

    def persistent_jewels(self):
        """Bench detections of the arming window grouped by position; a group is a jewel when it was seen
        in at least CAPTURE_PRESENCE of the frames. Returns each jewel's most confident detection, and how
        many jewels are clearly present (CAPTURE_STRONG) - only that count has to be steady before capture."""
        frames = list(self.arm_frames)
        simplified = getattr(self, 'simplified_trigger', False)
        groups = []
        for k, sample in enumerate(frames):
            for d in sample[1]:
                # same jewel: centre close, or boxes mostly overlapping (a thin bangle's centre jumps around
                # between frames - 14-10 it was counted twice)
                for g in groups:
                    if np.hypot(*(d.c - g["c"])) <= (CLUSTER_PX*getattr(self,'camera_scale',1.)) or box_iou(d.box, g["box"]) >= CLUSTER_IOU:
                        g["frames"].add(k)
                        if d.conf > g["best"].conf:
                            g["best"] = d
                        break
                else:
                    groups.append({"c": d.c.copy(), "box": d.box, "best": d, "frames": {k}})
        def same_piece(group, other):
            box, previous = group['best'].box, other['best'].box
            if box_iou(box, previous) >= CLUSTER_IOU:
                return True
            if not simplified or not group['frames'].isdisjoint(other['frames']):
                return False
            # A partly covered piece can leave a small mask inside its original
            # box. A fragment that only appears in its absence cannot add an ID.
            box, previous = np.asarray(box), np.asarray(previous)
            overlap = np.maximum(0, np.minimum(box[2:], previous[2:])-np.maximum(box[:2], previous[:2]))
            smaller = min(np.prod(box[2:]-box[:2]), np.prod(previous[2:]-previous[:2]))
            return smaller > 0 and np.prod(overlap) >= REACQ_COVER * smaller

        merged = []
        for group in sorted(groups, key=lambda item: -len(item['frames'])):
            previous = next((item for item in merged if same_piece(group, item)), None)
            if previous is None:
                merged.append(group)
            else:
                previous['frames'].update(group['frames'])
        groups = merged
        share = [len(g["frames"]) / max(1, len(frames)) for g in groups]
        visible = [g['best'] for g, r in zip(groups, share) if r >= CAPTURE_PRESENCE]
        return visible, sum(r >= CAPTURE_STRONG for r in share)

    def still_frame(self, frame):
        """The capture image: median of the last frames (the scene is steady by now), which removes
        sensor noise before the Otsu cut-out and SigLIP."""
        if len(self.recent) < 3:
            return frame
        return np.median(np.stack(list(self.recent)), axis=0).astype(np.uint8)

    def capture(self, frame, yolo_dets):
        """Still capture once the stone is placed: YOLO counts the jewels; each one is cut out on white from
        the repos' Otsu jewellery mask (inside its YOLO mask) and classified once - SigLIP2 with the
        correction gallery, plus a closed-ring shape check for bangles / finger rings.
        Returns [(det, item, label, confidence)] in reading order (top to bottom, then left to right)."""
        self.status.emit("Capturing: counting and classifying the jewels...")
        if self.model is not None and not self.continuous_enabled:  # one sharper pass on the still image for small pieces the live pass misses
            sharp, _ = self.detect(self.model, frame, self.roi, imgsz=CAPTURE_IMGSZ)

            def known(d):  # already counted, or a piece of a counted jewel
                return any(np.hypot(*(d.c - y.c)) <= (CLUSTER_PX*getattr(self,'camera_scale',1.))
                           or (y.box[0] - 20 <= d.c[0] <= y.box[2] + 20 and y.box[1] - 20 <= d.c[1] <= y.box[3] + 20)
                           for y in yolo_dets)
            def seen_live(d):  # detected at least once while counting
                return any(np.hypot(*(d.c - y.c)) <= (CLUSTER_PX*getattr(self,'camera_scale',1.)) for _, ds in self.arm_frames for y in ds)
            extra = [d for d in sharp if self.roi_dist(d.c) >= (EDGE_MARGIN_PX*getattr(self,'camera_scale',1.)) and not self.on_stone(d.c, margin=0)
                     and not known(d) and (seen_live(d) or d.conf >= CAPTURE_EXTRA_CONF)]
            if extra:
                self.event.emit(f"Capture: the sharper pass found {len(extra)} more small jewel(s)", "info")
                yolo_dets = list(yolo_dets) + extra
        otsu = None if self.continuous_enabled else jewellery_mask(frame, self.roi, self.stone_box())
        dets = sorted(yolo_dets, key=lambda d: (int(d.box[1]), int(d.box[0])))
        jewels = []
        for d in dets:
            if d.mask is not None and not self.continuous_enabled:
                crop, cmask, bbox = jewel_crop(frame, otsu, d.mask, d.origin)
            else:
                x1, y1, x2, y2 = (int(v) for v in d.box)
                crop, cmask, bbox = frame[y1:y2, x1:x2].copy(), np.ones((y2 - y1, x2 - x1), np.uint8), (x1, y1, x2, y2)
            item = {"bbox": bbox, "crop_bgr": crop, "source": "",
                    "thumb": crop_box(frame, d.box).copy()}  # the jewel as it lies, for the status table
            jewels.append((d, item, "", 0.0))
        self.event.emit(f"Capture: YOLO counted {len(jewels)} jewel(s)", "info")
        if not self.continuous_enabled:
            self.save_capture(frame, jewels)
        # Continuous evidence/ID pictures are written by the independent recorder.
        return jewels

    def save_capture(self, frame, jewels):
        """Evidence like the repos: the annotated capture and each jewel's Otsu crop, in captures/."""
        try:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            os.makedirs(CAPTURE_DIR, exist_ok=True)
            annotated = frame.copy()
            for i, (_, item, label, conf) in enumerate(jewels, 1):
                x1, y1, x2, y2 = item["bbox"]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (20, 184, 166), 3)
                cv2.putText(annotated, f"J{i}", (x1, max(24, y1 - 8)), FONT, 0.9, (20, 184, 166), 2)
                cv2.imwrite(os.path.join(CAPTURE_DIR, f"{stamp}_J{i}.png"), item["crop_bgr"])
            cv2.imwrite(os.path.join(CAPTURE_DIR, f"{stamp}_capture.jpg"), annotated)
        except Exception as e:
            self.event.emit(f"Could not save the capture: {e}", "info")

    def update_tracks(self, dets, t, frame=None):
        """v4 (16-10): rojeweltrack finds the jewels; boxes are followed by position from frame to frame; a box that
        stands still is identified by the per-session ResNet18 ID model (puts a jewel back under its ID, and
        corrects IDs swapped when jewels slid over each other). Closed world: no new IDs after lock."""
        started=time.perf_counter()
        self.cur_frame = frame
        if frame is not None:
            self.update_motion(frame, t)
        self.mark_stable(dets, t)
        if self.tracking_strategy is not None:
            try:self.tracking_strategy.prepare(self,dets,t,frame)
            except Exception as exc:self.restore_current_tracking(exc)
        free = list(range(len(dets)))
        match = {}  # track index -> detection index
        ready = self.id_model is not None and self.id_model.ready and frame is not None
        # 1: jewels seen a moment ago -> by position (Hungarian on distance + size)
        active = [i for i, tr in enumerate(self.tracks) if t - tr.det_seen < TRACK_KEEP_S]
        if ready and isinstance(self.id_model, IdentityMatcher):
            with self.resources.slot('identity'):
                self.score_contested(dets, active, frame, t)
        for i, j in self.assign(active, free, dets, t, self.motion_cost):
            match[i] = j
            free.remove(j)
        # the ID model overrules position: a jewel followed onto a box the model is sure is "not a jewel" (clutter,
        # a rub mark) lets go of it; boxes outside the ROI are checked before they can raise "left the ROI"
        if ready:
            for i, j in list(match.items()):
                d = dets[j]
                if not (self.is_stable(d, t) or self.roi_dist(d.c) < 0):
                    continue
                jid, p = self.identify(frame, d)
                if jid is None and p >= ID_MIN_PROB:
                    del match[i]
        # 2: a standing-still detection nobody took -> the jewel the ID model says it is (put back after being
        # carried / rubbed). If that jewel is on another box that the model does not see as it (still, or outside
        # the ROI), it moves to the recognised one.
        if ready:
            for j in list(free):
                d = dets[j]
                if not self.is_stable(d, t) or self.roi_dist(d.c) <= 0:
                    continue  # outside the ROI a box is never given a jewel's ID (only followed out, step 1)
                jid, p = self.identify(frame, d)
                i = next((k for k, tr in enumerate(self.tracks) if tr.id == jid), None)
                if i is None or p < ID_MIN_PROB:
                    continue
                if i in match:
                    other = dets[match[i]]
                    if not (self.is_stable(other, t) or self.roi_dist(other.c) < 0)                             or self.identify(frame, other)[0] == jid:
                        continue
                    free.append(match[i])  # hand the wrong box back
                match[i] = j
                free.remove(j)
        # 3: a lost jewel whose last box lies inside a detection nobody took is that jewel (its track followed a
        # piece of it, or it was put back on the same spot); not on the stone (rub marks)
        for i in sorted((i for i in range(len(self.tracks)) if i not in match), key=lambda i: -self.tracks[i].area):
            tr, best = self.tracks[i], None
            bx = tr.box
            area = max(1.0, float((bx[2] - bx[0]) * (bx[3] - bx[1])))
            for j in free:
                d = dets[j]
                if self.on_stone(d.c, margin=0) or self.roi_dist(d.c) <= 0:
                    continue  # not on the stone (rub marks), not outside the ROI
                ix = min(bx[2], d.box[2]) - max(bx[0], d.box[0])
                iy = min(bx[3], d.box[3]) - max(bx[1], d.box[1])
                cover = max(0, ix) * max(0, iy) / area
                if cover >= REACQ_COVER and (best is None or cover > best[0]):
                    best = (cover, j)
            if best is not None:
                match[i] = best[1]
                free.remove(best[1])
        # closed world: if only one jewel is out of sight, a still, unclaimed box on the bench that the ID model does
        # not call "not a jewel" is that jewel (16-10: an earring put down a little away was left unclaimed)
        lost = [i for i in range(len(self.tracks)) if i not in match]
        if ready and len(lost) == 1:
            tr = self.tracks[lost[0]]
            cands = []
            for j in free:
                d = dets[j]
                if (not self.is_stable(d, t) or self.roi_dist(d.c) <= 0 or self.on_stone(d.c, margin=0)
                        or not 0.25 <= d.area / max(tr.area, 1.0) <= 4.0):
                    continue
                jid, p = self.identify(frame, d)
                if jid is None and p >= ID_MIN_PROB:
                    continue  # the model is sure it is not a jewel
                if jid is not None and jid != tr.id and p >= ID_MIN_PROB:
                    continue  # the model is sure it is another jewel
                cands.append(j)
            if cands:
                j = min(cands, key=lambda j: float(np.hypot(*(dets[j].c - tr.pos))))
                match[lost[0]] = j
                free.remove(j)
        # 4: IDs swapped? a followed jewel that stands still is checked once by the ID model
        if ready:
            self.check_swaps(match, dets, frame, t)
        # apply, with the movement score (how much the centre jitters: the rubbed jewel moves most)
        seen = set(match)
        for i, tr in enumerate(self.tracks):
            if i in match:
                d = dets[match[i]]
                step = float(np.hypot(*(d.c - tr.pos))) if t - tr.last_seen < 0.5 else 0.0
                tr.move = (1 - MOVE_EMA) * tr.move + MOVE_EMA * step
                tr.correct(d, t)
            else:
                tr.move *= 1 - MOVE_EMA
        for i, tr in enumerate(self.tracks):
            if i in match:
                tr.spot, tr.removed_since = "jewel", None
                if frame is not None:  # how its spot looks with the jewel there
                    tr.det_patch = spot_patch(frame, tr.det_box)
            elif frame is not None and t - tr.last_seen > 0.3:
                tr.spot = self.spot_state(tr, frame)
                tr.removed_since = (tr.removed_since or t) if tr.spot == "removed" else None
        if self.continuous_enabled and frame is not None:
            for i, tr in enumerate(self.tracks):
                tr.in_hand = i in seen and self.hand_contact(tr, frame)
        self.update_rubbing(t)
        self.update_acid(t)
        for i, tr in enumerate(self.tracks):
            self.evaluate(tr, i in seen, t)
            if self.continuous_enabled and (getattr(tr, 'in_hand', False) or tr.spot == 'hand'
                    or (tr.spot == 'removed' and getattr(self, 'moving_now', False))):
                tr.hand_last = t
            self.check_done(tr, i in seen, t)

        if self.tracking_strategy is not None:
            self.tracking_strategy.profile.add('unmatched_jewels',len(self.tracks)-len(seen))
            self.tracking_strategy.profile.add('tracking')
            self.tracking_strategy.profile.latency('tracking',time.perf_counter()-started)
            if self.tracking_strategy.failure:self.restore_current_tracking(self.tracking_strategy.failure)

    @staticmethod
    def hand_contact(tr, frame):
        # A visible jewel can still be held. Reuse the existing skin-colour cue
        # around its segmented pixels; absence alone never becomes hand evidence.
        mask = tr.det_mask
        if mask is None:
            return False
        ox, oy = map(int, tr.det_origin)
        fh, fw = frame.shape[:2]
        mh, mw = mask.shape
        scale = pixel_scale(frame.shape)
        pad = max(1, round(8*scale))
        x1, y1 = max(0, ox-pad), max(0, oy-pad)
        x2, y2 = min(fw, ox+mw+pad), min(fh, oy+mh+pad)
        if x2 <= x1 or y2 <= y1:
            return False
        local = np.zeros((y2-y1, x2-x1), np.uint8)
        ix1, iy1, ix2, iy2 = max(ox, x1), max(oy, y1), min(ox+mw, x2), min(oy+mh, y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return False
        local[iy1-y1:iy2-y1, ix1-x1:ix2-x1] = (mask[iy1-oy:iy2-oy, ix1-ox:ix2-ox] > 0).astype(np.uint8)
        contact = cv2.dilate(local, np.ones((2*pad+1,2*pad+1), np.uint8)) > 0
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        skin = (hsv[:,:,0] <= SKIN_H_MAX) & (hsv[:,:,1] >= SKIN_S_MIN) & (hsv[:,:,2] > 60)
        return np.count_nonzero(skin & contact) >= max(60*scale**2, .12*np.count_nonzero(contact))

    def score_contested(self, dets, active, frame, t):
        """A box that could be one of several jewels is scored against every jewel by the superpixel signature
        (~9 ms), so the matching can tell them apart while they move (rubbing): when two or more followed jewels
        could claim it by position, or when a jewel is out of sight (in the hand, longer than TRACK_KEEP_S it is no
        longer followed, and the jewel still being followed would take its box when it comes back: 16-10, 26-10).
        With every jewel seen and one claimant per box there is nothing to confuse."""
        someone_missing = len(dets) < len(self.tracks) or len(active) < len(self.tracks)
        strategy=self.tracking_strategy
        for d in strategy.ordered(dets) if strategy is not None else dets:
            if strategy is not None:strategy.context(d)
            d.sig = None
            claimants = sum(1 for i in active if (strategy.gate(self.tracks[i],d,t,self.gate_dist)
                            if strategy is not None else self.gate_dist(self.tracks[i],d,t))[1])
            if len(self.tracks) >= 2 and (claimants >= 2 or (claimants >= 1 and someone_missing)):
                crop = crop_box(frame, d.box)
                # A stable detection can carry an exact signature across frames.
                # A changed crop, including a partly covered jewel, is rescored.
                gallery = self.id_model.index
                cached = d.signature_cache
                if cached is not None and cached[0] is gallery and np.array_equal(cached[1], crop):
                    d.sig = cached[2]
                else:
                    with self.resources.measure('tracking_slic'):
                        d.sig = self.id_model.signature_scores(crop)
                    d.signature_cache = (gallery, crop.copy(), d.sig)
            if claimants >= 1 and someone_missing and len(self.tracks) >= 2:
                # a jewel is out of sight: the full verdict (FAISS gallery + superpixels, answers only when sure)
                # decides whether this box may be taken by a jewel that was seen all along. Cached while the box
                # stands still (mark_stable keeps it), so only a moving box pays ~25 ms per frame.
                self.identify(frame, d)

    def update_motion(self, frame, t):
        """Is anything (a hand) moving over the bench? Sets self.still_since (None while moving)."""
        h, w = frame.shape[:2]
        g = cv2.cvtColor(cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
        key = (self.roi.tobytes() if self.roi is not None else b"", g.shape)
        if getattr(self, "motion_key", None) != key:
            self.motion_key, self.motion_prev = key, None
            self.motion_roi = np.zeros(g.shape, bool)
            if self.roi is not None:
                m = np.zeros(g.shape, np.uint8)
                cv2.fillPoly(m, [(self.roi.reshape(-1, 2) / 8).astype(np.int32)], 1)
                self.motion_roi = m > 0
            else:
                self.motion_roi[:] = True
            self.still_since = t
        prev, self.motion_prev = self.motion_prev, g
        if prev is None or not self.motion_roi.any():
            return
        inside = self.motion_roi
        g = g * (float(np.median(prev[inside])) / max(float(np.median(g[inside])), 1.0))  # exposure changes
        moving = float(np.mean(np.abs(g - prev)[inside] > MOTION_DIFF)) >= MOTION_MIN_FRAC
        self.moving_now = moving
        if moving:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = t

    def bench_still_for(self, t):
        since = getattr(self, "still_since", None)
        return 0.0 if since is None else t - since

    def spot_state(self, tr, frame):
        """Where a jewel out of sight was last seen: "jewel" (looks as before: still there), "removed" (its pixels
        now show white bench) or "hand" (covered: dark, skin, sandal...)."""
        if self.still_there(tr):
            return "jewel"
        m = tr.det_mask
        if m is None:
            return "hand"
        ox, oy = (int(v) for v in tr.det_origin)
        h, w = m.shape
        fh, fw = frame.shape[:2]
        region = frame[max(0, oy):min(fh, oy + h), max(0, ox):min(fw, ox + w)]
        m = m[max(0, -oy):max(0, -oy) + region.shape[0], max(0, -ox):max(0, -ox) + region.shape[1]]
        if region.size == 0 or not (m > 0).any():
            return "hand"
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)[m > 0]
        # "white bench" relative to the bench right around the box (shade and light differ across the bench)
        x1, y1, x2, y2 = (int(v) for v in tr.det_box)
        scale = pixel_scale(frame.shape)
        pad = max(1, round(40*scale))
        ring = cv2.cvtColor(frame[max(0, y1 - pad):min(fh, y2 + pad), max(0, x1 - pad):min(fw, x2 + pad)],
                            cv2.COLOR_BGR2HSV).reshape(-1, 3)
        bench = ring[(ring[:, 1] < BG_WHITE_S_MAX) & (ring[:, 2] > 90)]
        bench_v = float(np.median(bench[:, 2])) if len(bench) > 50*scale**2 else float(BG_WHITE_V_MIN)
        white = (hsv[:, 1] < BG_WHITE_S_MAX) & (hsv[:, 2] > 0.85 * bench_v)
        return "removed" if float(white.mean()) >= SPOT_WHITE else "hand"

    def mark_stable(self, dets, t):
        """Each detection: since when it stands still (same place as in the previous frames)."""
        prev = getattr(self, "prev_stable", [])
        for d in dets:
            d.stable_since, d.idres = t, None
            d.evidence_id_checked_at = -float('inf')
            for p in prev:
                if np.hypot(*(d.c - p.c)) <= (STABLE_MOVE_PX*getattr(self,'camera_scale',1.)) and box_iou(d.box, p.box) >= 0.6:
                    d.stable_since = p.stable_since
                    d.idres = p.idres  # same still detection: keep its ID-model answer
                    d.id_checked_at = getattr(p, 'id_checked_at', -float('inf'))
                    d.signature_cache = p.signature_cache
                    d.evidence_id_checked_at = getattr(p, 'evidence_id_checked_at', -float('inf'))
                    break
        self.prev_stable = dets

    @staticmethod
    def is_stable(d, t):
        return d.stable_since is not None and t - d.stable_since >= STABLE_S

    def check_swaps(self, match, dets, frame, t):
        """A jewel that is followed and now stands still: if the ID model is sure it is another jewel, correct the
        IDs (jewels slid over each other / were swapped while in the hand)."""
        for i, j in list(match.items()):
            d = dets[j]
            if self.roi_dist(d.c) <= 0:
                continue  # a jewel followed out of the ROI keeps its ID (its "left the ROI" alert is about it)
            if not self.is_stable(d, t) or getattr(d, "idres", None) is not None and d.idres[0] == self.tracks[i].id:
                continue
            jid, p = self.identify(frame, d)
            if jid is None or jid == self.tracks[i].id or p < ID_SWAP_PROB:
                continue
            k = next((n for n, tr in enumerate(self.tracks) if tr.id == jid), None)
            if k is None:
                continue
            if k in match:  # the other jewel is visible too: swap only if its detection does not look like it
                other = dets[match[k]]
                if self.is_stable(other, t) and self.identify(frame, other)[0] == jid:
                    continue
                match[i], match[k] = match[k], j
            else:
                match[k] = j
                del match[i]
            self.tracks[k].last_seen = t - 1.0  # a jump: correct() resets the velocity
            self.tracks[i].last_seen = min(self.tracks[i].last_seen, t - 1.0)
            self.event.emit(f"IDs corrected: this jewel is J{jid} (ResNet18 {p:.2f}), "
                            f"not J{self.tracks[i].id}", "info")

    def assign(self, track_idx, det_idx, dets, t, cost_fn):
        """Hungarian assignment of the given tracks to the given detections; returns (track, det) pairs."""
        if not track_idx or not det_idx:
            return []
        BIG = 1e9
        cost = np.array([[cost_fn(self.tracks[i], dets[j], t) for j in det_idx] for i in track_idx])
        rows, cols = linear_sum_assignment(cost)
        return [(track_idx[r], det_idx[c]) for r, c in zip(rows, cols) if cost[r, c] < BIG]

    def gate_dist(self, tr, d, t):
        dist = float(np.hypot(*(d.c - tr.predicted(t))))
        return dist, dist <= (GATE_PX + REACQ_SPEED_PX_S * (t - tr.last_seen))*getattr(self,'camera_scale',1.)

    def motion_cost(self, tr, d, t):
        strategy=self.tracking_strategy
        dist, inside = strategy.gate(tr,d,t,self.gate_dist) if strategy is not None else self.gate_dist(tr,d,t)
        if not inside:
            return 1e9
        if self.roi_dist(d.c) < 0 and (t - tr.last_seen > OUT_FOLLOW_GAP_S or dist > (OUT_FOLLOW_PX*getattr(self,'camera_scale',1.))):
            # outside the ROI only by being followed there step by step; never by a search jump (16-10: J3's
            # track jumped onto gold-looking clutter beside the bench -> false "left the ROI")
            return 1e9
        if self.on_stone(d.c, margin=0) and not self.on_stone(tr.pos):
            # onto the stone only by moving there (carried / rubbed), never by jumping onto a still rub mark
            if self.is_stable(d, t) and self.id_model is not None and self.id_model.ready \
                    and getattr(self, "cur_frame", None) is not None:
                jid, p = self.identify(self.cur_frame, d)
                if jid != tr.id:
                    return 1e9
        cost = dist + (SIZE_WEIGHT*getattr(self,'camera_scale',1.)) * abs(np.log(d.area / tr.area))
        res = d.idres
        if res is not None and res[0] is not None and res[0] != tr.id and res[1] >= ID_MIN_PROB:
            return 1e9  # the ID model is sure this box is another jewel (the one out of sight, now back)
        if d.sig:  # contested box: how well it fits this jewel against the others
            mine = d.sig.get(tr.id, 0.0)
            if max(d.sig.values()) - mine >= SIG_VETO_MARGIN:
                return 1e9  # another jewel is clearly the one on this box
            cost += (APP_MOVING_PX*getattr(self,'camera_scale',1.)) * (1.0 - mine)
        return cost

    def siglip_input(self, frame, d):
        ox, oy = (int(v) for v in d.origin)
        h, w = d.mask.shape
        img = frame[oy:oy + h, ox:ox + w]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        bench = (hsv[:, :, 1] < BG_WHITE_S_MAX) & (hsv[:, :, 2] > BG_WHITE_V_MIN)
        jewel = ((d.mask > 0) & ~bench).astype(np.uint8) * 255
        return self.siglip, img, siglip_mask(img, d.mask, jewel), False

    # ---- rubbing (visual part of run-local4.py) ----
    def update_rubbing(self, t):
        if self.rubber is None or self.stone_box() is None:
            if self.rubber is not None:
                self.rubber.reset()
            if self.stone_box() is None:
                for tr in self.tracks:
                    if not tr.rubbed:
                        tr.rub_time, tr.rub_last = 0.0, 0.0
                        for field in ('rub_boxes', 'rub_masks', 'rub_marks'):
                            marks = getattr(tr, field, None)
                            if marks is not None:
                                marks.clear()
            self.rub_track = None
            self.rub_ev, self.rubbing_now = None, False
            return
        ev, rubbing, ts = self.rubber.snapshot()
        if self.continuous_enabled:
            fresh = 0 <= t-ts < RUB_GAP_S
            self.rub_ev = ev if fresh else None
            self.rubbing_now = bool(rubbing and fresh)
            return  # identity comes from in-hand/under-hand history, not stone entry
        fresh = 0 <= t - ts < RUB_GAP_S
        # Display gold immediately on entry, independently of rubbing credit.
        self.rub_ev = ev if fresh and self.acid_pending_id is None else None
        self.rubbing_now = (rubbing and fresh and self.acid_pending_id is None
                            and self.rub_reference_ready)
        if self.acid_pending_id is not None:
            self.rubber.active = False
            return
        if not self.rubbing_now or ev is None:
            return
        tr = self.rub_track
        if tr is None or tr.acid_done or tr not in self.tracks or t - tr.rub_last > RUB_GRACE_S:
            tr = self.rub_track = self.pick_rubbed_jewel(ev, t)
        if tr is None:
            return
        if t - tr.rub_last < RUB_GAP_S:  # continuous rubbing
            tr.rub_time += t - tr.rub_last
        tr.rub_last = t
        tr.rub_boxes.append(ev["box"])
        tr.rub_masks.append((ev["mask"], ev["origin"]))
        if not hasattr(tr, 'rub_marks'):
            tr.rub_marks = deque(maxlen=30)
        tr.rub_marks.append((ev["mask"], ev["origin"], ev.get('stone', self.stone_box())))
        if not tr.rubbed and tr.rub_time >= RUB_CONFIRM_S:
            tr.rubbed = True
            self.acid_pending_id = tr.id
            self.acid_token = None
            self.rubber.active = False
            tr.rub_img = self.rub_spot_image(ev)
            self.event.emit(f"J{tr.id} RUBBED: return it to the bench, outside the stone, and let it settle for testing", "info")
            self.emit_jewel_table()

    def rub_spot_image(self, ev):
        """Freeze an unannotated crop from the current rubbing observation's frame."""
        frame = getattr(self, "cur_frame", None)
        if frame is None:
            return None
        # Use this observation's box, not historical masks projected onto a new frame.
        x1, y1, x2, y2 = map(int, ev["box"])
        h, w = frame.shape[:2]
        pad = 40  # include the hand and stone around the jewellery
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def rub_focus(self, t):
        """True while a jewel is being rubbed: the others rest on the bench (see RUB_FOCUS)."""
        if not RUB_FOCUS or self.rubber is None:
            return False
        self.update_rubbing(t)
        if self.rubbing_now:
            self.focus_last_rub = t
        if not self.focus:
            if self.rubbing_now and t >= self.focus_block_until:
                self.focus, self.focus_check_t = True, t
                self.focus_resting = {tr.id for tr in self.tracks
                                      if t - tr.det_seen < REID_AFTER_S and tr.state == "OK"
                                      and not self.on_stone(tr.pos, margin=0)}
                for tr in self.tracks:
                    tr.focus_miss = 0
        elif t - self.focus_last_rub > RUB_FOCUS_EXIT_S:
            self.focus = False
        return self.focus

    def update_focus(self, dets, t, frame):
        """Rubbing focus step. dets is None between the bench checks: resting jewels are taken as lying where
        they are. At a check each must still be detected at its place; anything else on the bench (a resting
        jewel moved or gone, a jewel put back, a hand reaching in) ends the focus and full tracking takes over."""
        resting = [tr for tr in self.tracks if tr.id in self.focus_resting]
        if dets is not None:
            bench = [d for d in dets if not self.on_stone(d.c, margin=0)]
            used = set()
            for tr in resting:
                x1, y1, x2, y2 = tr.box
                near = [j for j, d in enumerate(bench) if j not in used
                        and (np.hypot(*(d.c - tr.pos)) <= (RUB_FOCUS_MATCH_PX*getattr(self,'camera_scale',1.))
                             or (x1 <= d.c[0] <= x2 and y1 <= d.c[1] <= y2))]
                if near:
                    used.update(near)  # a chain may come as several pieces
                    tr.focus_miss = 0
                else:
                    tr.focus_miss += 1
            if any(tr.focus_miss >= 2 for tr in resting) or len(used) < len(bench):
                self.focus = False
                self.focus_block_until = t + RUB_FOCUS_COOLDOWN_S
                self.update_tracks(dets, t, frame)
                return
        seen = set()
        for i, tr in enumerate(self.tracks):
            if tr.id in self.focus_resting and tr.focus_miss == 0:
                tr.last_seen = tr.det_seen = t
                seen.add(i)
        self.update_acid(t)
        for i, tr in enumerate(self.tracks):
            self.evaluate(tr, i in seen, t)
            if self.continuous_enabled and (getattr(tr, 'in_hand', False) or tr.spot == 'hand'
                    or (tr.spot == 'removed' and getattr(self, 'moving_now', False))):
                tr.hand_last = t
            self.check_done(tr, i in seen, t)

    def pick_rubbed_jewel(self, ev, t):
        """Only a jewel that left its place can be rubbed (17-10: the RUBBED label landed on a jewel lying beside the
        stone - its box jumped about under the hand, so it looked like it was moving). In order:
        a jewel seen ON the stone (centre inside it) that moves; else the jewel out of sight (in the hand) that went
        out of sight last; else a jewel lying on the stone. A jewel lying beside the stone is never credited."""
        on_stone = [tr for tr in self.tracks if not tr.acid_done and t - tr.det_seen <= 0.5 and self.on_stone(tr.pos, margin=0)]
        movers = [tr for tr in on_stone if tr.move > 2.0]
        if movers:
            return max(movers, key=lambda tr: (not tr.rubbed, tr.move))
        in_hand = [tr for tr in self.tracks if not tr.acid_done and t - tr.det_seen > 0.3 and tr.state not in ("LEFT_ROI", "MISSING")]
        if in_hand:
            return max(in_hand, key=lambda tr: (not tr.rubbed, tr.det_seen))  # the one picked up last
        if on_stone:
            return max(on_stone, key=lambda tr: (not tr.rubbed, tr.move))
        return None

    # ---- local temporal acid test, bound to the confirmed rubbed jewel ----
    def update_acid(self, t):
        # Capture/detection/classification runs on AcidTestThread after the click.
        # Legacy acid-application detection must never complete a jewel here.
        return

    def set_new_rub_target(self, jewel_id, target):
        with self.lock:
            tr = next((tr for tr in self.tracks if tr.id == jewel_id), None)
            if (tr is None or not tr.rubbed or tr.acid_done or self.acid_pending_id != jewel_id
                    or self.acid_token is not None):
                raise RuntimeError("This rubbing check no longer belongs to the pending jewel")
            tr.new_rub_target = target
            tr.acid_roi_mask, tr.acid_roi_stone = target.roi_mask.copy(), target.stone
            # Keep the rubbing photo; the confirmed mark remains in the acid target.
            self.emit_jewel_table()

    def update_acid_target(self, payload):
        with self.lock:
            if payload['token'] != self.acid_token or payload['jewel_id'] != self.acid_pending_id:
                return False
            tr = next((tr for tr in self.tracks if tr.id == self.acid_pending_id), None)
            if tr is None or getattr(tr, 'new_rub_target', None) is None:
                return False
            tr.acid_roi_mask = payload['roi_mask'].copy()
            tr.acid_roi_stone = tuple(payload['stone'])
            self.preview.clear()
            return True

    def begin_acid_test(self, ph_verification_enabled=True):
        with self.lock:
            if self.acid_token is not None:
                raise RuntimeError("An acid test is already running")
            tr = next((tr for tr in self.tracks if tr.id == self.acid_pending_id), None)
            if tr is None or not tr.rubbed or tr.acid_done:
                raise RuntimeError("Rub a jewel first")
            target = getattr(tr, 'new_rub_target', None)
            if target is None:
                raise RuntimeError("Confirm the new rubbed mask before starting acid verification")
            stone = target.stone  # verified by the Start capture, even if the live detector misses
            if stone is None:
                raise RuntimeError("A confirmed stone snapshot is required")
            if self.grabber is None:
                raise RuntimeError("Camera is unavailable")
            latest_frame, latest_ts = self.grabber.latest()
            if latest_frame is None or time.time() - latest_ts > STREAM_TIMEOUT_S:
                raise RuntimeError("Camera is unavailable or its last frame is stale")
            if target.roi_mask.shape != latest_frame.shape[:2] or not np.any(target.roi_mask):
                raise RuntimeError("The confirmed new-rub ROI does not match this camera frame")
            streak = target.streak
            self.acid_token = uuid.uuid4().hex
            self.acid_ph_required = bool(ph_verification_enabled)
            tr.acid_crop = None
            context = dict(jewel_id=tr.id, token=self.acid_token, batch_id=self.acid_batch_id,
                           stone=tuple(stone), streak=streak, grabber=self.grabber,
                           stone_getter=self.stone_box, ph_verification_enabled=self.acid_ph_required,
                           rub_target=target, roi_mask=target.roi_mask.copy())
            self.emit_jewel_table()
            return context

    def update_acid_crop(self, payload):
        with self.lock:
            if payload['token'] != self.acid_token or payload['jewel_id'] != self.acid_pending_id:
                return False
            tr = next((tr for tr in self.tracks if tr.id == self.acid_pending_id), None)
            if tr is None:
                return False
            tr.acid_crop = payload['crop']
            return True

    def finish_acid_test(self, payload):
        with self.lock:
            if payload['token'] != self.acid_token or payload['jewel_id'] != self.acid_pending_id:
                return False  # cancelled/reset/reconnected results cannot change a new batch
            tr = next((tr for tr in self.tracks if tr.id == self.acid_pending_id), None)
            if tr is None:
                return False
            record = payload['result']
            ph_result = record.get('ph_verification', {}).get('result')
            if (ph_result != 'ACIDIC_REACTION_VERIFIED'
                    and not (not self.acid_ph_required and ph_result == 'SKIPPED_BY_OPERATOR')):
                return False
            tr.acid_result = record
            tr.acid_done, tr.acid_box = True, tuple(record['detector_bbox'])
            self.acid_pending_id = self.acid_token = None
            self.stone_cleanup_pending = True
            self.invalidate_rub_reference()
            prediction = record['prediction']
            label = {'gold_22k': '22K GOLD', 'non_gold': 'NON-GOLD', 'invalid': 'INVALID (acid model)'}[prediction['prediction']]
            self.event.emit(f"J{tr.id}: {label} ({prediction['confidence']:.1%}). Clean and dry the stone; its next reference will be captured automatically", "info")
            self.emit_jewel_table()
            return True

    def fail_acid_test(self, token, message):
        with self.lock:
            if token != self.acid_token:
                return False
            self.acid_token = None
            self.event.emit(f"J{self.acid_pending_id}: {message}. Prepare the streak and retry", "alert")
            self.emit_jewel_table()
            return True

    def check_done(self, tr, seen, t):
        if self.continuous_enabled:
            return
        """DONE = rubbed and acid tested, then seen off the stone lying still for DONE_SETTLE_S."""
        if not tr.rubbed or tr.done or (ACID_REQUIRED and not tr.acid_done):
            return
        still = (seen and tr.state == "OK" and not self.on_stone(tr.pos)
                 and float(np.hypot(*tr.vel)) <= (SETTLE_SPEED_PX_S*getattr(self,'camera_scale',1.)))
        if not still:
            tr.settle_since = None
        elif tr.settle_since is None:
            tr.settle_since = t
        elif t - tr.settle_since >= DONE_SETTLE_S:
            tr.done = True
            acid = ", acid tested" if tr.acid_done else ""
            self.event.emit(f"J{tr.id} DONE (rubbed{acid} and placed back)", "info")
            self.emit_jewel_table()

    def still_there(self, tr):
        """The jewel's spot looks as it did when it was last detected: it is lying there, only missed."""
        frame = getattr(self, "cur_frame", None)
        ref = getattr(tr, "det_patch", None)
        if frame is None or ref is None:
            return False
        cur = spot_patch(frame, tr.det_box)
        if cur is None:
            return False
        a, b = cur - cur.mean(), ref - ref.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        return den > 1e-6 and float((a * b).sum()) / den >= STILL_THERE_NCC

    def evaluate(self, tr, seen, t):
        old = tr.state
        d = self.roi_dist(tr.pos)
        if seen:
            if d < 0:
                tr.out_frames += 1
                new = "LEFT_ROI" if tr.out_frames >= OUT_FRAMES else old
            elif old == "LEFT_ROI" and d < (EDGE_MARGIN_PX*getattr(self,'camera_scale',1.)):
                new = old  # back only once well inside: a box centre hopping on the edge alarmed twice
            else:
                tr.out_frames = 0
                new = "OK"
        else:
            lost = t - tr.last_seen
            if old in ("LEFT_ROI", "MISSING"):
                new = old  # latched until the jewel is seen inside the ROI again
            elif t - tr.rub_last <= RUB_GRACE_S:
                new = "RUBBING"  # in the hand on the stone: no alert
            elif (tr.spot == "removed" and tr.removed_since is not None and t - tr.rub_last > RUB_GRACE_S
                  and t - max(tr.removed_since, tr.rub_last) >= REMOVED_ALERT_S
                  and self.bench_still_for(t) >= BENCH_STILL_S):
                new = "MISSING"  # its place shows bare bench, it was not rubbed nor put back, and no hand is moving
                                 # over the bench any more (the hands have gone)
            elif lost > 0.3:
                new = "OCCLUDED"  # out of sight: in the hand / under a hand
            else:
                new = old
        if new != old:
            tr.state = new
            if new == "LEFT_ROI":
                self.event.emit(f"J{tr.id} MISSING - left the ROI", "alert")
            elif new == "MISSING":
                self.event.emit(f"J{tr.id} MISSING - removed from the bench (not rubbed, not put back)", "alert")
            elif old in ("LEFT_ROI", "MISSING") and new == "OK":
                self.event.emit(f"J{tr.id} back on the bench", "info")

    def _publish_gold_preview(self, frame, detections, timestamp):
        overlay = np.zeros_like(frame)
        for det in detections:
            x, y = det.origin
            h, w = det.mask.shape
            overlay[y:y+h, x:x+w][det.mask > 0] = RUB_GOLD_COLOR
        self.gold_preview.publish(overlay, timestamp)

    def draw(self, vis, dets, t):
        if self.roi is not None:
            cv2.polylines(vis, [self.roi], True, ROI_COLOR, 2)
        if self.test_roi is not None:
            cv2.polylines(vis, [self.test_roi.astype(np.int32)], True, (255, 180, 30), 2)
            tx, ty = self.test_roi.reshape(-1, 2).min(axis=0).astype(int)
            cv2.putText(vis, 'STONE TEST ROI', (tx, max(20, ty-8)), FONT, .6, (255, 180, 30), 2)
        settings = getattr(self, 'recording_settings', None)
        points = (self.recording_area_points if settings and 'margin_percent' in settings
                  else settings.get('points', ()) if settings else ())
        box = None if self.simplified_trigger or self.without_grip else pixel_box(points, vis.shape)
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(vis, 'STONE GRIP AREA'+(' (PROVISIONAL)' if getattr(self,'recording_area_provisional',False) else ''), (x1, max(20, y1-8)), FONT, .6, (0, 165, 255), 2)
        stone = self.stone_box()
        pending_id = self.continuous_pending_id if self.continuous_enabled else self.acid_pending_id
        pending = next((tr for tr in self.tracks if tr.id == pending_id), None)
        roi_mask = getattr(pending, 'acid_roi_mask', None)
        roi_stone = getattr(pending, 'acid_roi_stone', None)
        if self.continuous_enabled and self.continuous_mask is not None:
            roi_mask, roi_stone = self.continuous_mask['mask'], self.continuous_mask['stone']
        if roi_stone is not None and (self.continuous_enabled or getattr(pending, "new_rub_target", None) is not None):
            stone = roi_stone  # keep the confirmed region through hand/model interference
        if stone is not None:
            sx1, sy1, sx2, sy2 = (int(round(float(v))) for v in stone)
            cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), STONE_COLOR, 2)
            cv2.putText(vis, "STONE", (sx1 + 5, sy1 + 22), FONT, 0.7, STONE_COLOR, 2)
        if (roi_mask is not None and roi_mask.shape == vis.shape[:2] and stone is not None
                and roi_stone is not None and box_iou(stone, roi_stone) >= .95):
            draw_acid_roi(vis, roi_mask)
            if self.continuous_enabled and self.continuous_target_uncertain:
                cv2.putText(vis, 'RUB LOCATION: VISIBILITY UNCERTAIN', (15, 65), FONT, .65, (0, 180, 255), 2)
        if self.rub_ev is not None:
            ev = self.rub_ev
            ox, oy = ev["origin"]
            region = vis[oy:oy + ev["mask"].shape[0], ox:ox + ev["mask"].shape[1]]
            region[ev["mask"] > 0] = RUB_GOLD_COLOR
            if self.rubbing_now:
                who = f" J{self.rub_track.id}" if self.rub_track is not None else ""
                cv2.putText(vis, "RUBBING" + who, (int(ev["box"][0]), max(int(ev["box"][1]) - 8, 14)), FONT, 0.8,
                            RUB_GOLD_COLOR, 2)
        for p in self.draft:
            cv2.circle(vis, p, 5, (0, 255, 255), -1)
        if len(self.draft) > 1:
            cv2.polylines(vis, [np.array(self.draft, np.int32)], False, (0, 255, 255), 1)
        if SHOW_REJECTED:
            for d in self.rejected:
                x1, y1, x2, y2 = d.box
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 140), 1)
                cv2.putText(vis, f"not gold {d.gold:.0%}", (x1, max(y1 - 4, 12)), FONT, 0.5, (0, 0, 140), 1)
        for d in dets:  # raw detections, thin grey (on the stone they may be the jewel or a rub mark: no label)
            if self.roi is not None and self.roi_dist(d.c) <= 0:
                continue  # outside the ROI: not a jewel of ours (only used to see a tracked jewel leave)
            x1, y1, x2, y2 = d.box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (130, 130, 130), 1)
        alerts = []
        for tr in self.tracks:
            col = COLORS[tr.state]
            name = f"J{tr.id}"  # the type is only listed in the side panel, not predicted on the video
            label = name if tr.state == "OK" else f"{name} {tr.state}"
            if self.continuous_enabled and getattr(tr, "in_hand", False):
                label = f"{name} in hand"
            if tr.state in ("OK", "OCCLUDED", "RUBBING"):
                if tr.done:
                    col, label = DONE_COLOR, f"{name} DONE"
                elif tr.rubbed and tr.acid_done:
                    col, label = ACID_COLOR, f"{name} ACID RESULT READY"
                    if tr.settle_since is not None:
                        label += f" {t - tr.settle_since:.0f}/{DONE_SETTLE_S:.0f}s"
                elif tr.rubbed and ACID_REQUIRED:
                    col, label = RUBBED_COLOR, f"{name} RUBBED - acid?"
                elif tr.rubbed:
                    col, label = RUBBED_COLOR, f"{name} RUBBED"
                    if tr.settle_since is not None:
                        label += f" {t - tr.settle_since:.0f}/{DONE_SETTLE_S:.0f}s"
                elif tr.state == "RUBBING":
                    label += f" {tr.rub_time:.1f}/{RUB_CONFIRM_S:.1f}s"
            x1, y1, x2, y2 = (int(v) for v in tr.box)
            if t - tr.last_seen < 0.3:  # seen now: solid box
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cv2.circle(vis, tuple(int(v) for v in tr.pos), 4, col, -1)
            else:  # out of sight: dashed box where it was last seen
                away = t - max(tr.last_seen, tr.rub_last)
                if self.continuous_enabled and tr.state in ("LEFT_ROI", "MISSING"):
                    label = f"{name} MISSED"
                if tr.state == "OCCLUDED":
                    if tr.spot == "hand":
                        label = f"{name} under a hand"
                    elif tr.spot == "removed" and tr.removed_since is not None:
                        label = (f"{name} in hand" if self.bench_still_for(t) < BENCH_STILL_S
                                 else f"{name} removed {t - max(tr.removed_since, tr.rub_last):.0f}/{REMOVED_ALERT_S:.0f}s")
                    else:
                        label = f"{name} not seen (still there?)"
                dashed_rect(vis, (x1, y1), (x2, y2), col)
            cv2.putText(vis, label, (x1, max(y1 - 6, 14)), FONT, 0.7, col, 2)
            if tr.state in ("LEFT_ROI", "MISSING"):
                alerts.append(f"J{tr.id} {tr.state}")
        bottom = vis.shape[0] - 15
        if self.mode == "ARMING":
            if self.arm_wait_stone:
                text = f"Lay the jewels in the ROI, then place the touchstone ({self.arm_count} on the bench)"
            else:
                text = (f"Stone placed: {self.arm_count} jewels detected - capturing when steady "
                        f"({self.stable:.0%})")
            cv2.putText(vis, text, (10, bottom), FONT, 0.7, (0, 255, 255), 2)
        elif self.mode == "LOCKED":
            done = sum(tr.done for tr in self.tracks)
            steps = "Rubbed + acid result + back" if ACID_REQUIRED else "Rubbed and back"
            text = f"{steps} (DONE): {done}/{len(self.tracks)}"
            if self.focus:
                text += "   |   rubbing: other jewels held in place"
            if self.id_model is not None and not self.id_model.ready:
                text += "   |   preparing jewel identities..."
            if self.acid_pending_id is not None:
                text += f"   |   J{self.acid_pending_id}: " + ("acid test running" if self.acid_token else "click Start acid test")
            cv2.putText(vis, text, (10, bottom), FONT, 0.8, DONE_COLOR, 2)
        if self.continuous_enabled:
            stage = dict(self.continuous_stage, mask_uncertain=self.continuous_target_uncertain and self.continuous_mask is not None)
            draw_workflow(vis, stage, [tr.id for tr in self.tracks if tr.done], self.continuous_acid)
        if alerts:
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 42), (0, 0, 255), -1)
            cv2.putText(vis, "ALERT: " + ", ".join(alerts), (10, 30), FONT, 0.9, (255, 255, 255), 2)
        return vis


def load_camera_settings():
    cams = json.loads(json.dumps(DEFAULT_CAMERAS))
    try:
        with open(CAMERA_FILE) as f:
            saved = json.load(f)
        cams["mode"] = saved.get("mode", cams["mode"]) if "usb" in saved else "usb"  # USB is now the default
        for key in CAMERA_MODES:
            cams[key].update(saved.get(key, {}))
    except Exception:
        pass
    cams['usb'].setdefault('resolution', USB_RESOLUTIONS[0])
    return cams


# ---------------- GUI ----------------
class VideoLabel(QtWidgets.QLabel):
    clicked = QtCore.pyqtSignal(int, int, bool)  # x, y in frame pixels, is_left_button

    def __init__(self):
        super().__init__("No video")
        self.setMinimumSize(800, 450)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background:#111; color:#888;")
        self.frame_size = None
        self.image=QtGui.QImage()
        self.feed_status=''
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent,True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)

    def sizeHint(self):
        # A camera frame must not change the containing layout's size hint.
        return QtCore.QSize(800,450)

    def image_rect(self):
        if self.image.isNull():return QtCore.QRect()
        area=self.contentsRect()
        size=self.image.size().scaled(area.size(),QtCore.Qt.KeepAspectRatio)
        return QtCore.QRect(area.x()+(area.width()-size.width())//2,
                            area.y()+(area.height()-size.height())//2,size.width(),size.height())

    def set_feed_status(self,status):
        if status!=self.feed_status:
            self.feed_status=status;self.update()

    def set_frame(self, img, source_size=None):
        if img.isNull():return
        self.frame_size = source_size or (img.width(), img.height())
        self.image=QtGui.QImage(img)
        self.update()

    def paintEvent(self,event):
        # Paint background, image and diagnostics together into Qt's backing
        # store. setPixmap/resize feedback no longer runs on every camera tick.
        painter=QtGui.QPainter(self)
        painter.fillRect(self.rect(),QtGui.QColor('#111'))
        if not self.image.isNull():
            painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform,True)
            painter.drawImage(self.image_rect(),self.image)
        else:
            painter.setPen(QtGui.QColor('#aaa'))
            painter.drawText(self.rect(),QtCore.Qt.AlignCenter,'No video')
        if self.feed_status:
            area=QtCore.QRect(0,0,self.width(),34)
            painter.fillRect(area,QtGui.QColor(20,20,20,230))
            painter.setPen(QtGui.QColor('#efc777'))
            painter.drawText(area.adjusted(10,0,-10,0),QtCore.Qt.AlignVCenter,self.feed_status)
        painter.end()

    def mousePressEvent(self, e):
        if not self.frame_size or self.image.isNull():
            return
        area=self.image_rect();pw,ph=area.width(),area.height()
        if not pw or not ph:return
        ox,oy=area.x(),area.y()
        x = (e.x() - ox) * self.frame_size[0] / pw
        y = (e.y() - oy) * self.frame_size[1] / ph
        if 0 <= x < self.frame_size[0] and 0 <= y < self.frame_size[1]:
            self.clicked.emit(int(x), int(y), e.button() == QtCore.Qt.LeftButton)


def beep():
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(2500, 400), daemon=True).start()
    except ImportError:
        QtWidgets.QApplication.beep()


class MainWindow(QtWidgets.QWidget):
    ZONE_NAMES = {"roi": "ROI", "stone": "stone", "test": "test position"}

    def __init__(self, *, auto_connect=True):
        super().__init__()
        self.setWindowTitle("Jewel Guard")
        self.worker = None
        self.retiring_workers = []
        self.disconnect_timer=QtCore.QTimer(self)
        self.disconnect_timer.setInterval(100)
        self.disconnect_timer.timeout.connect(self.finish_disconnect)
        self.close_after_disconnect=False
        self.reconnect_after_disconnect=False
        self.reset_timer = QtCore.QTimer(self)
        self.reset_timer.setInterval(100)
        self.reset_timer.timeout.connect(self.finish_reset)
        self.zones = self.load_zones()  # {"roi": [...], "stone": [...]}
        self.draft = []
        self.drawing = None  # None, "roi" or "stone"

        self.cameras = self.load_cameras()
        self.cam_mode = QtWidgets.QComboBox()
        for key, name in CAMERA_MODES.items():
            self.cam_mode.addItem(name, key)
        self.cam_ip = QtWidgets.QLineEdit()
        self.cam_ip.setPlaceholderText("camera IP")
        self.cam_ip.setFixedWidth(120)
        self.cam_stream = QtWidgets.QComboBox()
        self.cam_stream.addItems(["Main stream", "Sub stream"])
        self.cam_user = QtWidgets.QLineEdit()
        self.cam_user.setPlaceholderText("user")
        self.cam_user.setFixedWidth(80)
        self.cam_pass = QtWidgets.QLineEdit()
        self.cam_pass.setPlaceholderText("password")
        self.cam_pass.setEchoMode(QtWidgets.QLineEdit.Password)
        self.cam_pass.setFixedWidth(100)
        self.cam_usb = QtWidgets.QComboBox()  # USB mode: which camera ...
        self.cam_usb.addItems([f"Camera {i}" for i in range(4)])
        self.cam_usb.setToolTip("USB camera number (0 = the first one Windows found)")
        self.cam_res = QtWidgets.QComboBox()  # ... and its resolution
        for resolution, label in zip(USB_RESOLUTIONS, ('2K', 'Full HD', 'HD')):
            self.cam_res.addItem(resolution.replace('x', ' × ')+' ('+label+')', resolution)
        self.cam_res.setToolTip("Experimental USB source resolution · 2K, Full HD or HD. Reconnect to apply.")
        self.btn_af = QtWidgets.QPushButton("Anti-flicker")
        self.btn_af.setToolTip("Camera shutter matched to the mains light (USB camera)")
        self.af_dialog, self.af_last = None, ""
        self.url = QtWidgets.QLineEdit()  # Custom URL mode only
        self.url.setPlaceholderText("rtsp://... or 0 for a webcam")
        self.cam_mode_key = None
        self.btn_conn = QtWidgets.QPushButton("Connect")
        self.video = VideoLabel()
        self.btn_roi = QtWidgets.QPushButton("Draw ROI")
        self.btn_stone = QtWidgets.QPushButton("Draw stone")
        self.btn_test = QtWidgets.QPushButton("Draw test position ROI")
        self.stone_grip_margin = QtWidgets.QSpinBox()
        self.stone_grip_margin.setRange(0, 100)
        self.stone_grip_margin.setSuffix(" %")
        self.stone_grip_margin.setValue(self.zones.get('stone_grip_margin_percent', 25))
        self.stone_grip_margin.setToolTip("Extra width and height on each side of the detected stone. Changes apply between jewel cycles.")
        self.pinch_distance = QtWidgets.QSpinBox()
        self.pinch_distance.setRange(1, 3000)
        self.pinch_distance.setSuffix(" px at 2K")
        self.pinch_distance.setValue(self.zones.get('pinch_px', 460))
        self.pinch_distance.setToolTip("Maximum thumb–index distance in source camera pixels. Increase for a wider bangle grip.")
        self.pinch_hand = QtWidgets.QComboBox()
        self.pinch_hand.addItems(["Any", "Right", "Left"])
        self.pinch_hand.setCurrentText(self.zones.get('pinch_hand', 'Any'))
        self.pinch_hand.setToolTip("Use the model's hand labels shown in the preview to choose the rubbing hand.")
        self.box_gold_fallback = QtWidgets.QCheckBox("Stone-area gold fallback")
        self.box_gold_fallback.setChecked(self.zones.get('box_gold_fallback', False))
        self.hand_model_status = QtWidgets.QLabel()
        self.btn_clear = QtWidgets.QPushButton("Clear zones")
        # J | jewel (crop at capture) | Rubbed | rub spot (image, once rubbed) | Acid test - updated as they happen
        self.acid_models = AcidModelCache()
        self.rub_models = RubPhotoModels()
        self.rub_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rub-photos')
        self.rub_job = self.rub_cycle = self.rub_cycle_key = None
        self.rub_cleanup = None
        self.rub_display_result = None
        self.auto_gate = self.auto_gate_key = self.auto_hold = None
        self.chk_auto_test = QtWidgets.QCheckBox("Automatic tests (ON)")
        self.chk_auto_test.setChecked(True)
        self.chk_auto_test.setToolTip("Return the rubbed jewel to the bench and keep it and the stone settled for 2 seconds. pH runs first when ON; Ready follows automatically.")
        self.btn_rub_reference = QtWidgets.QPushButton("Capture / retake rubbing reference")
        self.rub_instruction = QtWidgets.QLabel("Waiting for a visible stone to capture its starting marks.")
        self.rub_instruction.setWordWrap(True)
        self.chk_existing_rub_marks = QtWidgets.QCheckBox("Show existing rub marks (OFF)")
        self.chk_existing_rub_marks.setToolTip("Show green starting-mark overlays for development. Detection stays active when hidden.")
        self.phase_label = QtWidgets.QLabel("PROCESS: Waiting for before-stone capture")
        self.multi_region_mode = QtWidgets.QComboBox()
        self.multi_region_mode.addItems(['Current Logic', 'Multi-Region Logic', 'Compare Only'])
        self.multi_region_mode.setToolTip('Select before connecting. Locked until the entire session finishes. Acid testing is independent of jewellery tracking optimization.')
        self.multi_region_mode.currentTextChanged.connect(self.select_multi_region_mode)
        self.reaction_classification_mode=QtWidgets.QComboBox()
        self.reaction_classification_mode.addItems(CLASSIFICATION_MODES)
        self.reaction_classification_mode.currentTextChanged.connect(self.select_reaction_classification)
        self.reaction_results=QtWidgets.QLabel('Independent reaction classification: Current Logic')
        self.reaction_results.setWordWrap(True)
        self.reaction_result_history={}
        self.trigger_mode = QtWidgets.QComboBox()
        self.trigger_mode.addItems(TRIGGER_MODES)
        self.trigger_mode.currentTextChanged.connect(self.select_recording_trigger)
        self.tracking_optimization_mode = QtWidgets.QComboBox()
        self.tracking_optimization_mode.addItems(TRACKING_MODES)
        self.tracking_optimization_mode.currentTextChanged.connect(self.select_tracking_optimization)
        self.performance_profiling = QtWidgets.QCheckBox('Enable Performance Profiling')
        self.performance_profiling.toggled.connect(self.select_performance_profiling)
        self.recovery_mode = QtWidgets.QComboBox()
        self.recovery_mode.addItems(RECOVERY_MODES)
        self.evidence_mode = QtWidgets.QComboBox()
        self.evidence_mode.addItems(EVIDENCE_MODES)
        self.resource_mode = QtWidgets.QComboBox()
        self.resource_mode.addItems(RESOURCE_MODES)
        self.resource_mode.setToolTip('Offline Compare uses Current Logic live. Replay all modes with the resource benchmark.')
        self.runtime_defaults = (torch.get_num_threads(), cv2.getNumThreads())
        self.tracking_performance = QtWidgets.QLabel('Performance profiling disabled')
        self.tracking_performance.setWordWrap(True)
        self.tracking_performance.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.btn_compare_tracking=QtWidgets.QPushButton('Compare recorded session')
        self.btn_compare_tracking.clicked.connect(self.compare_recorded_tracking)
        self.comparison_process=QtCore.QProcess(self)
        self.comparison_process.finished.connect(self.tracking_comparison_finished)
        self.comparison_process.errorOccurred.connect(lambda _: self.tracking_comparison_finished(-1))
        self.last_session_directory=None
        self.multi_region_status = QtWidgets.QLabel('Multi-region testing: Current Logic')
        self.multi_region_status.setWordWrap(True)
        self.phase_label.setWordWrap(True)
        self.phase_label.setStyleSheet("font-weight: bold; font-size: 15px; color: #075985;")
        self.activity_status_label=QtWidgets.QLabel('RECORDER — waiting for surveillance')
        self.activity_status_label.setWordWrap(True)
        self.activity_status_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.activity_status_label.setStyleSheet('font-weight: bold; color: #075985; padding: 8px; background: #e0f2fe; border: 1px solid #7dd3fc;')
        self.done_label = QtWidgets.QLabel("Completed jewels: none")
        self.stone_readiness_label = QtWidgets.QLabel('Stone localization: pending; recording buffer starts with surveillance.')
        self.stone_readiness_label.setWordWrap(True)
        self.done_label.setStyleSheet("font-weight: bold; color: #16803c;")
        self.before_instruction = QtWidgets.QLabel("Before stone: not captured yet")
        self.before_preview = QtWidgets.QLabel("Before stone image")
        self.before_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.before_preview.setMinimumHeight(100)
        self.before_preview.setMaximumHeight(150)
        self.contact_instruction=QtWidgets.QLabel("Rubbing contact: not observed")
        self.contact_instruction.setWordWrap(True)
        self.contact_preview=QtWidgets.QLabel("Timestamped rubbing contact")
        self.contact_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.contact_preview.setMaximumHeight(160)
        self.rub_preview = QtWidgets.QLabel("New rubbing mask")
        self.rub_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.rub_preview.setMinimumHeight(160)
        self.rub_preview.setMaximumHeight(210)
        self.acid_thread = self.acid_owner = None
        self.acid_ui_token = None
        self.acid_error_message = None
        self.acid_logged_phase = None
        self.btn_start_acid = QtWidgets.QPushButton("Rub a jewel to enable acid test")
        self.btn_start_acid.setEnabled(False)
        self.btn_stone_ready = QtWidgets.QPushButton("Ready for stone test")
        self.btn_stone_ready.setEnabled(False)
        self.btn_cancel_acid = QtWidgets.QPushButton("Cancel acid test")
        self.btn_cancel_acid.setEnabled(False)
        self.acid_instruction = QtWidgets.QLabel("Automatic recording. Rub a jewel and return it; no Ready or Retake step.")
        self.report_label = QtWidgets.QLabel("PDF: saved automatically with the session")
        self.report_label.setWordWrap(True)
        self.report_label.setOpenExternalLinks(True)
        self.storage_label = QtWidgets.QLabel("Storage: completed jewels are compressed automatically")
        self.storage_label.setWordWrap(True)
        self.btn_review_recordings = QtWidgets.QPushButton("Review acid samples / classify or discard")
        self.btn_review_recordings.clicked.connect(self.review_acid_recordings)
        self.btn_recordings_folder = QtWidgets.QPushButton("Open session recordings folder")
        self.btn_recordings_folder.clicked.connect(self.open_recordings_folder)
        self.recordings_location = QtWidgets.QLabel(
            "Recordings saved automatically to: " + os.path.join(CAPTURE_DIR, "sessions"))
        self.recordings_location.setWordWrap(True)
        self.recordings_location.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.recordings_review_process = None
        self.acid_instruction.setWordWrap(True)
        self.chk_ph_verification = QtWidgets.QCheckBox("pH verification (ON)")
        self.chk_ph_verification.setChecked(True)
        self.chk_ph_verification.setToolTip("On: verify pH paper before the stone test. Off: skip pH paper and continue to stone readiness.")
        self.acid_duration = QtWidgets.QDoubleSpinBox()
        self.acid_duration.setRange(1, 120)
        self.acid_duration.setValue(5)
        self.acid_duration.setSuffix(" s observation")
        self.acid_grade = QtWidgets.QLineEdit()
        self.acid_grade.setPlaceholderText("Acid grade / batch (optional)")
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.cellDoubleClicked.connect(self.open_table_recording)
        self.table.setHorizontalHeaderLabels(["J", "Jewel", "Rubbing evidence", "Rub spot", "Acid", "Result", "Acid crop"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.setStyleSheet("font-size: 14px;")
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        for c in (1, 3, 6):
            hdr.setSectionResizeMode(c, QtWidgets.QHeaderView.Stretch)
        self.table.setMinimumHeight(260)
        self.table.setToolTip("Green row = capture finished; the acid model result is shown separately")
        self.btn_packet = QtWidgets.QPushButton("Packet Sealing + OCR")
        self.btn_packet.setEnabled(False)
        self.packet_status = QtWidgets.QLabel("Waiting for each jewel capture attempt to finish.")
        self.packet_status.setWordWrap(True)
        self.btn_packet.setToolTip("Continue packet surveillance with current identities and evidence uncertainty; camera ownership transfers safely.")
        self.btn_reset = QtWidgets.QPushButton("Reset (re-arm)")
        self.lbl_status = QtWidgets.QLabel("Not connected")
        self.log = QtWidgets.QListWidget()

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Camera:"))
        top.addWidget(self.cam_mode)
        for w in (self.cam_usb, self.cam_res, self.btn_af, self.cam_ip, self.cam_stream, self.cam_user, self.cam_pass):
            top.addWidget(w)
        top.addWidget(self.url, 1)
        top.addStretch(1)
        top.addWidget(self.btn_conn)

        form = QtWidgets.QFormLayout()

        side = QtWidgets.QVBoxLayout()
        side.addWidget(self.btn_roi)
        side.addWidget(self.btn_stone)
        side.addWidget(self.btn_test)
        form.addRow("Stone grip margin", self.stone_grip_margin)
        form.addRow("Pinch distance", self.pinch_distance)
        form.addRow("Trigger hand", self.pinch_hand)
        form.addRow(self.hand_model_status)
        form.addRow(self.box_gold_fallback)
        side.addWidget(self.btn_clear)
        side.addLayout(form)
        side.addWidget(self.btn_reset)
        side.addWidget(self.btn_packet)
        side.addWidget(self.packet_status)
        side.addWidget(self.btn_rub_reference)
        side.addWidget(self.activity_status_label)
        side.addWidget(self.phase_label)
        self.experimental_features = QtWidgets.QGroupBox('Experimental Features')
        experimental_form=QtWidgets.QFormLayout(self.experimental_features)
        experimental_form.addRow('Recording trigger', self.trigger_mode)
        experimental_form.addRow('Jewellery Tracking Optimization',self.tracking_optimization_mode)
        experimental_form.addRow('Multiple Acid Detection',self.multi_region_mode)
        experimental_form.addRow('Acid Reaction Classification',self.reaction_classification_mode)
        experimental_form.addRow(self.performance_profiling)
        experimental_form.addRow('Recorded recovery',self.recovery_mode)
        experimental_form.addRow('Inference resources',self.resource_mode)
        experimental_form.addRow('Evidence processing',self.evidence_mode)
        experimental_form.addRow(self.btn_compare_tracking)
        experimental_form.addRow(self.tracking_performance)
        side.addWidget(self.experimental_features)
        side.addWidget(self.multi_region_status)
        side.addWidget(self.reaction_results)
        side.addWidget(self.stone_readiness_label)
        side.addWidget(self.done_label)
        side.addWidget(self.before_instruction)
        side.addWidget(self.before_preview)
        side.addWidget(self.contact_instruction)
        side.addWidget(self.contact_preview)
        side.addWidget(self.rub_instruction)
        side.addWidget(self.chk_existing_rub_marks)
        side.addWidget(self.rub_preview)
        side.addWidget(self.chk_auto_test)
        side.addWidget(self.chk_ph_verification)
        side.addWidget(self.acid_duration)
        side.addWidget(self.acid_grade)
        side.addWidget(self.btn_start_acid)
        side.addWidget(self.btn_stone_ready)
        side.addWidget(self.btn_cancel_acid)
        side.addWidget(self.acid_instruction)
        side.addWidget(self.report_label)
        side.addWidget(self.storage_label)
        side.addWidget(self.btn_review_recordings)
        side.addWidget(self.btn_recordings_folder)
        side.addWidget(self.recordings_location)
        # Continuous capture has no manual test handoff or retry controls.
        for control in (self.btn_rub_reference, self.btn_start_acid, self.btn_stone_ready,
                        self.btn_cancel_acid, self.chk_auto_test, self.chk_ph_verification,
                        self.acid_duration, self.acid_grade):
            control.hide()
        side.addWidget(self.lbl_status)
        self.lbl_jewels = QtWidgets.QLabel("Jewels: counted when the stone is placed")
        side.addWidget(self.lbl_jewels)
        side.addWidget(self.table, 2)
        side.addWidget(QtWidgets.QLabel("Events"))
        side.addWidget(self.log, 1)
        side_w = QtWidgets.QWidget()
        side_w.setLayout(side)
        side_w.setMinimumWidth(540)

        mid = QtWidgets.QHBoxLayout()
        mid.addWidget(self.video, 1)
        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setWidget(side_w)
        side_scroll.setMinimumWidth(560)
        mid.addWidget(side_scroll)

        root = QtWidgets.QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(mid, 1)

        self.btn_conn.clicked.connect(self.toggle_connect)
        self.btn_af.clicked.connect(self.open_antiflicker)
        self.cam_mode.setCurrentIndex(max(0, list(CAMERA_MODES).index(self.cameras.get("mode", "network"))))
        self.show_camera(self.cam_mode.currentData())
        self.cam_mode.currentIndexChanged.connect(self.switch_camera)
        self.btn_roi.clicked.connect(lambda: self.toggle_draw("roi"))
        self.btn_stone.clicked.connect(lambda: self.toggle_draw("stone"))
        self.btn_test.clicked.connect(lambda: self.toggle_draw("test"))
        self.stone_grip_margin.valueChanged.connect(self.save_recording_settings)
        self.pinch_distance.valueChanged.connect(self.save_recording_settings)
        self.pinch_hand.currentTextChanged.connect(self.save_recording_settings)
        self.box_gold_fallback.toggled.connect(self.save_recording_settings)
        self.btn_clear.clicked.connect(self.clear_zones)
        self.btn_reset.clicked.connect(self.rearm)
        self.btn_rub_reference.clicked.connect(lambda: self.capture_rub_reference(manual=True))
        self.chk_auto_test.toggled.connect(self.auto_test_changed)
        self.chk_ph_verification.toggled.connect(self.ph_verification_changed)
        self.chk_existing_rub_marks.toggled.connect(self.existing_rub_marks_changed)
        self.btn_start_acid.clicked.connect(self.start_acid_test)
        self.btn_stone_ready.clicked.connect(self.ready_for_stone_test)
        self.btn_cancel_acid.clicked.connect(lambda: self.cancel_acid_test())
        self.video.clicked.connect(self.on_click)

        self.beep_until = 0.0
        self.beep_timer = QtCore.QTimer(self)
        self.beep_timer.timeout.connect(self.beep_tick)
        self.preview_timer = QtCore.QTimer(self)
        self.preview_timer.timeout.connect(self.refresh_preview)
        self.preview_timer.start(PREVIEW_INTERVAL_MS)
        self.rub_timer = QtCore.QTimer(self)
        self.rub_timer.timeout.connect(self.rub_guidance_tick)
        self.rub_timer.start(200)
        self.preview_key = None
        self.set_running(False)
        from packet_stage import PacketStage
        self.packet_stage = PacketStage(self)
        self.btn_packet.clicked.connect(self.packet_stage.begin)
        loaded = [self.ZONE_NAMES[k] for k in ("roi", "stone", "test") if self.zones[k]]
        if loaded:
            self.add_log("Loaded saved " + " and ".join(loaded), "info")
        if auto_connect:
            QtCore.QTimer.singleShot(0, self.toggle_connect)  # independent development default

    def open_recordings_folder(self):
        directory = os.path.join(CAPTURE_DIR, "sessions")
        os.makedirs(directory, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(directory))

    def review_acid_recordings(self):
        if (self.recordings_review_process is not None
                and self.recordings_review_process.state() != QtCore.QProcess.NotRunning):
            self.add_log("The recordings reviewer is already open; select its window.", "info")
            return
        lab = os.environ.get("EMBSYS_REVIEWER_DIR") or os.path.join(os.path.dirname(os.path.dirname(SCRIPT_DIR)), "puritytesting", "acid_temporal_lab")
        script = os.path.join(lab, "review_import.py")
        interpreter = os.path.join(lab, ".venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join(lab, ".venv", "bin", "python")
        if not os.path.isfile(script) or not os.path.isfile(interpreter):
            QtWidgets.QMessageBox.information(self, "Recordings reviewer unavailable",
                "The lab reviewer and its Python environment are required at:\n" + lab
                + "\n\nYour recordings are saved at:\n" + os.path.join(CAPTURE_DIR, "sessions"))
            return
        process = QtCore.QProcess(self)
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        for name in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR", "PYTHONPATH"):
            environment.remove(name)
        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(lab)
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.errorOccurred.connect(lambda error: self.add_log("Recordings reviewer could not start: " + process.errorString(), "info"))
        process.finished.connect(lambda code, status: self.add_log(
            "Recordings reviewer closed." if code == 0 else "Recordings reviewer error: " + bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")[-1500:], "info"))
        self.recordings_review_process = process
        process.start(interpreter, [script, "--captures", SCRIPT_DIR, "--dataset", os.path.join(lab, "dataset")])

    # ---- zones ----
    def load_zones(self):
        try:
            with open(ZONES_FILE) as f:
                data = json.load(f)
            zones = {k: [tuple(p) for p in data.get(k, [])] for k in ("roi", "stone", "test", "recording_box")}
            if 'pinch_px' in data:
                zones['pinch_px'] = int(data['pinch_px'])
            if data.get('pinch_hand') in ('Any', 'Right', 'Left'):
                zones['pinch_hand'] = data['pinch_hand']
            if 'stone_grip_margin_percent' in data:
                zones['stone_grip_margin_percent'] = int(data['stone_grip_margin_percent'])
            if 'box_gold_fallback' in data:
                zones['box_gold_fallback'] = bool(data['box_gold_fallback'])
            return zones
        except Exception:
            return {"roi": [], "stone": [], "test": []}

    def save_zones(self):
        # write to a temp file first so a crash mid-write can't corrupt the saved zones
        tmp = ZONES_FILE + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(self.zones, f)
            os.replace(tmp, ZONES_FILE)
        except OSError as e:
            self.add_log(f"Could not save zones: {e}", "alert")

    def zone_button(self, kind):
        return {"stone": self.btn_stone, "test": self.btn_test, "roi": self.btn_roi}[kind]

    def recording_settings(self):
        return dict(margin_percent=self.stone_grip_margin.value(),
                    hand=self.pinch_hand.currentText(),
                    pinch_px=self.pinch_distance.value(), gold_fallback=self.box_gold_fallback.isChecked())

    def save_recording_settings(self):
        settings = self.recording_settings()
        self.zones.update(pinch_px=settings['pinch_px'], box_gold_fallback=settings['gold_fallback'],
                          pinch_hand=settings['hand'],
                          stone_grip_margin_percent=settings['margin_percent'])
        self.save_zones()
        if self.worker:
            self.worker.set_recording_settings(settings)

    def toggle_draw(self, kind):
        if self.drawing == kind:
            self.finish_draw()
            return
        if self.drawing:
            self.finish_draw()
        self.drawing, self.draft = kind, []
        self.zone_button(kind).setText("Finish " + self.ZONE_NAMES[kind])

    def finish_draw(self):
        kind, self.drawing = self.drawing, None
        self.zone_button(kind).setText("Draw " + self.ZONE_NAMES[kind])
        if len(self.draft) >= 3:
            native_size = self.worker.frame_wh if self.worker else None
            calibrated = project_points(self.draft, native_size, REFERENCE_SIZE) if native_size else self.draft
            self.zones[kind] = [tuple(point) for point in np.asarray(calibrated).tolist()]
            self.save_zones()
            self.add_log(f"{self.ZONE_NAMES[kind]} saved (kept after restart)", "info")
            if self.worker:
                self.worker.set_zone(kind, self.zones[kind])
        else:
            self.add_log(f"{self.ZONE_NAMES[kind]} needs at least 3 points", "info")
        self.draft = []
        if self.worker:
            self.worker.set_draft([])

    def clear_zones(self):
        if QtWidgets.QMessageBox.question(self, "Clear zones", "Delete the saved ROI, stone and test position?") \
                != QtWidgets.QMessageBox.Yes:
            return
        self.zones = {"roi": [], "stone": [], "test": []}
        if os.path.exists(ZONES_FILE):
            os.remove(ZONES_FILE)
        if self.worker:
            self.worker.set_zone("roi", [])
            self.worker.set_zone("stone", [])
            self.worker.set_zone("test", [])
            self.worker.set_recording_settings(self.recording_settings())
        self.add_log("Zones cleared", "info")

    def on_click(self, x, y, left):
        if not self.drawing or not self.worker:
            return
        if left:
            self.draft.append((x, y))
            self.worker.set_draft(self.draft)
        else:
            self.finish_draw()

    # ---- camera connection ----
    def load_cameras(self):
        return load_camera_settings()

    def save_cameras(self):
        tmp = CAMERA_FILE + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(self.cameras, f, indent=2)
            os.replace(tmp, CAMERA_FILE)
        except OSError as e:
            self.add_log(f"Could not save camera settings: {e}", "alert")

    def show_camera(self, key):
        """Fill the top bar with the settings of connection `key`."""
        self.cam_mode_key = key
        cam = self.cameras[key]
        custom, usb = key == "custom", key == "usb"
        for w in (self.cam_ip, self.cam_stream, self.cam_user, self.cam_pass):
            w.setVisible(not custom and not usb)
        for w in (self.cam_usb, self.cam_res, self.btn_af):
            w.setVisible(usb)
        self.url.setVisible(custom)
        if custom:
            self.url.setText(str(cam.get("url", "")))
        elif usb:
            self.cam_usb.setCurrentIndex(int(cam.get("index", 0)))
            self.cam_res.setCurrentIndex(max(0, self.cam_res.findData(cam.get("resolution", USB_RESOLUTIONS[0]))))
        else:
            self.cam_ip.setText(cam["ip"])
            self.cam_stream.setCurrentIndex(int(cam.get("subtype", 0)))
            self.cam_user.setText(cam.get("user", ""))
            self.cam_pass.setText(cam.get("password", ""))

    def read_camera(self):
        """Store the top-bar fields into the current connection's settings."""
        key = self.cam_mode_key
        if key == "custom":
            self.cameras[key]["url"] = self.url.text().strip()
        elif key == "usb":
            self.cameras[key].update(index=self.cam_usb.currentIndex(), resolution=self.cam_res.currentData())
        elif key:
            self.cameras[key].update(ip=self.cam_ip.text().strip(), subtype=self.cam_stream.currentIndex(),
                                     user=self.cam_user.text().strip(), password=self.cam_pass.text())
            self.cameras[key].pop("antiflicker", None)
        self.cameras["mode"] = key

    def camera_source(self):
        cam = self.cameras[self.cam_mode_key]
        if self.cam_mode_key == "usb":
            return int(cam.get("index", 0))
        if self.cam_mode_key == "custom":
            text = str(cam.get("url", "")).strip()
            return int(text) if text.isdigit() else text
        return dahua_url(cam)

    def open_antiflicker(self):
        """Anti-flicker settings (as vision_app.py): on/off, mains frequency, shutter 1/N s; applied live."""
        if self.af_dialog is not None and self.af_dialog.isVisible():
            self.af_dialog.raise_()
            return
        af = {**AF_DEFAULT, **self.cameras["usb"].get("antiflicker", {})}
        dlg = self.af_dialog = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Anti-flicker (USB camera shutter)")
        dlg.setMinimumWidth(380)
        lay = QtWidgets.QVBoxLayout(dlg)
        chk = QtWidgets.QCheckBox("Enable anti-flicker (fixed shutter for the whole feed)")
        chk.setChecked(bool(af["enabled"]))
        lay.addWidget(chk)
        hz_row = QtWidgets.QHBoxLayout()
        hz_row.addWidget(QtWidgets.QLabel("Mains frequency:"))
        cmb = QtWidgets.QComboBox()
        cmb.addItem("50 Hz", 50)
        cmb.addItem("60 Hz", 60)
        cmb.setCurrentIndex(0 if int(af["mains_hz"]) == 50 else 1)
        hz_row.addWidget(cmb, 1)
        lay.addLayout(hz_row)
        lbl_shutter, lbl_note = QtWidgets.QLabel(), QtWidgets.QLabel()
        sld = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        sld.setRange(*AF_DENOM_RANGE)
        sld.setValue(max(AF_DENOM_RANGE[0], min(AF_DENOM_RANGE[1], int(af["shutter_denom"]))))
        sld.setPageStep(10)
        lay.addWidget(lbl_shutter)
        lay.addWidget(sld)
        lay.addWidget(lbl_note)

        def refresh():
            ms, safe = af_flicker_note(sld.value(), cmb.currentData())
            lbl_shutter.setText(f"Shutter: 1/{sld.value()} s")
            lbl_note.setText(f"Exposure ~{ms:.1f} ms ({'flicker-safe' if safe else 'may band under mains light'})")
            lbl_note.setStyleSheet("color: #2e7d32;" if safe else "color: #b26a00;")
        sld.valueChanged.connect(refresh)
        cmb.currentIndexChanged.connect(refresh)
        refresh()
        presets = QtWidgets.QHBoxLayout()
        for denom in (100, 50, 25):
            b = QtWidgets.QPushButton(f"1/{denom} s")
            b.clicked.connect(lambda _, d=denom: sld.setValue(d))
            presets.addWidget(b)
        lay.addLayout(presets)
        dlg.readback = QtWidgets.QLabel(self.af_last or "Camera: not applied yet")
        dlg.readback.setWordWrap(True)
        dlg.readback.setStyleSheet("color: #555; font-size: 11px;")
        lay.addWidget(dlg.readback)
        btn = QtWidgets.QPushButton("Apply")

        def apply():
            new = {**af, "enabled": chk.isChecked(), "mains_hz": int(cmb.currentData()),
                   "shutter_denom": int(sld.value())}
            self.cameras["usb"]["antiflicker"] = new
            self.save_cameras()
            if self.worker and self.cam_mode_key == "usb":
                self.worker.request_antiflicker(new)
                dlg.readback.setText("Applying on the live feed...")
            else:
                dlg.readback.setText("Saved: applied when the USB camera connects")
        btn.clicked.connect(apply)
        lay.addWidget(btn)
        dlg.show()

    def switch_camera(self):
        self.read_camera()  # keep what was typed for the previous connection
        self.show_camera(self.cam_mode.currentData())
        self.cameras["mode"] = self.cam_mode_key
        self.save_cameras()
        if self.worker:  # switching while connected: reconnect to the new feed
            self.add_log(f"Switching camera to {CAMERA_MODES[self.cam_mode_key]}", "info")
            if self.stop_worker():
                self.toggle_connect()
            else:self.reconnect_after_disconnect=True

    # ---- control ----
    def select_tracking_optimization(self, mode):
        if self.worker is not None:
            configuration=getattr(self.worker,'experimental_configuration',ExperimentalConfiguration())
            with QtCore.QSignalBlocker(self.tracking_optimization_mode):self.tracking_optimization_mode.setCurrentText(configuration.tracking_mode)
            return
        if mode=='Compare Mode':self.tracking_performance.setText('Compare Mode uses Current Logic live. After completing the session, click Compare recorded session to run each strategy sequentially.')
        else:self.tracking_performance.setText('Tracking mode selected for the next session: '+mode)

    def select_performance_profiling(self, checked):
        if self.worker is not None:
            configuration=getattr(self.worker,'experimental_configuration',ExperimentalConfiguration())
            with QtCore.QSignalBlocker(self.performance_profiling):self.performance_profiling.setChecked(configuration.profiling)

    def select_multi_region_mode(self, mode):
        worker = self.worker
        if worker is not None:
            configuration=getattr(worker,'experimental_configuration',ExperimentalConfiguration())
            with QtCore.QSignalBlocker(self.multi_region_mode):self.multi_region_mode.setCurrentText(configuration.acid_mode)
            self.multi_region_status.setText('Experimental configuration is locked until this session finishes.')
            return
        self.multi_region_status.setText(f'Multiple acid detection: {mode} selected for the next session.')

    def select_reaction_classification(self,mode):
        if self.worker is not None:
            configuration=getattr(self.worker,'experimental_configuration',ExperimentalConfiguration())
            with QtCore.QSignalBlocker(self.reaction_classification_mode):
                self.reaction_classification_mode.setCurrentText(configuration.classification_mode)
            return
        self.reaction_results.setText(mode + ' selected for the next session.')

    def show_reaction_result(self,payload):
        from engines.purity.reaction_jobs import result_text
        key=(payload['token'],payload['acid_test_id'])
        self.reaction_result_history[key]=result_text(payload)
        for test in payload.get('data',{}).get('acid_tests',[]):
            if test.get('application_at') is not None:
                item=dict(payload,acid_test_id=test['acid_test_id'],status=test['classification_status'])
                self.reaction_result_history[(payload['token'],test['acid_test_id'])]=result_text(item)
        self.reaction_results.setText('\n'.join(list(self.reaction_result_history.values())[-20:]))
        if payload.get('data') and payload['token']==getattr(self,'multi_region_token',None):
            from engines.purity.multi_region import diagnostic_text
            self.multi_region_status.setText(diagnostic_text(payload['data']))

    def compare_recorded_tracking(self):
        if self.worker is not None or self.comparison_process.state()!=QtCore.QProcess.NotRunning:return
        from engines.purity.deferred_classification import OFFLINE
        compare_evidence = self.evidence_mode.currentText() == 'Offline Compare'
        compare_classifier = self.reaction_classification_mode.currentText() == OFFLINE
        compare_resources = self.resource_mode.currentText() == RESOURCE_MODES[-1]
        if compare_resources or compare_classifier or compare_evidence:
            source, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, 'Select Full HD recording', self.last_session_directory or CAPTURE_DIR,
                'Video (*.avi *.mp4 *.mkv)')
        else:
            source = QtWidgets.QFileDialog.getExistingDirectory(
                self, 'Select completed purity session', self.last_session_directory or CAPTURE_DIR)
        if not source:return
        from pathlib import Path
        output=PURITY_DATA/'diagnostics'/'tracking_benchmarks'/('compare_'+uuid.uuid4().hex[:8])
        self.comparison_output=str(output)
        self.comparison_process.setProgram(sys.executable)
        script, source_option = (('benchmark_purity_resources.py', '--replay') if compare_resources or compare_classifier or compare_evidence
                                 else ('benchmark_tracking.py', '--session'))
        self.comparison_process.setArguments([str(Path(__file__).resolve().parents[2]/'development'/script),
            source_option, source, '--output', str(output)]
            + (['--compare-evidence'] if compare_evidence else ['--compare-classification'] if compare_classifier else []))
        self.comparison_process.start()
        self.btn_conn.setEnabled(False)
        for control in (self.trigger_mode,self.tracking_optimization_mode,self.multi_region_mode,self.reaction_classification_mode,self.performance_profiling,self.btn_compare_tracking,self.recovery_mode,self.resource_mode,self.evidence_mode):control.setEnabled(False)
        self.tracking_performance.setText('Comparing recorded tracking modes sequentially; live acquisition is disabled until comparison finishes.')

    def tracking_comparison_finished(self, code, *_):
        self.btn_conn.setEnabled(True)
        self.set_running(self.worker is not None)
        self.tracking_performance.setText(('Comparison saved to: ' if code==0 else 'Comparison failed; inspect: ')+getattr(self,'comparison_output','benchmark output'))

    def select_recording_trigger(self, mode):
        for control in (self.pinch_distance, self.pinch_hand, self.box_gold_fallback, self.stone_grip_margin):
            control.setEnabled(mode == TRIGGER_MODES[0])

    def set_running(self, running):
        unlocked=not running and self.worker is None and self.comparison_process.state()==QtCore.QProcess.NotRunning
        for control in (self.trigger_mode,self.tracking_optimization_mode,self.multi_region_mode,self.reaction_classification_mode,self.performance_profiling,self.btn_compare_tracking,self.recovery_mode,self.resource_mode,self.evidence_mode):control.setEnabled(unlocked)
        for w in (self.btn_roi, self.btn_stone, self.btn_test, self.btn_clear, self.btn_reset):
            w.setEnabled(running)
        self.select_recording_trigger(self.trigger_mode.currentText())
        for w in (self.url, self.cam_usb, self.cam_res, self.cam_ip, self.cam_stream, self.cam_user, self.cam_pass):
            w.setEnabled(not running)
        self.btn_conn.setText("Disconnect" if running else "Connect")
        self.hand_model_status.setText("Hand model: loading…" if running else "Hand model: connect camera to load")
        self.hand_model_status.setToolTip("")

    def toggle_connect(self):
        if self.comparison_process.state()!=QtCore.QProcess.NotRunning:
            self.lbl_status.setText('Wait for recorded comparison to finish before starting live surveillance.');return
        if self.worker:
            if not self.stop_worker():
                return
            self.lbl_status.setText("Not connected")
            return
        self.read_camera()
        self.save_cameras()
        source = self.camera_source()
        shown = (f"camera {source}" if isinstance(source, int) else urlparse(source).hostname or source)
        self.add_log(f"Connecting to {CAMERA_MODES[self.cam_mode_key]}: {shown}", "info")
        camera = self.cameras['usb'] if isinstance(source, int) else self.cameras[self.cam_mode_key]
        self.worker = Worker(source, self.zones["roi"], self.zones["stone"], camera=camera,
                             continuous=True, test_pts=self.zones.get('test'),
                             rub_models=self.rub_models, acid_models=self.acid_models,
                             calibration_size=REFERENCE_SIZE)
        self.worker.require_pickup_ownership = True
        self.worker.set_recording_settings(self.recording_settings())
        self.worker.configure_experiments(ExperimentalConfiguration(self.tracking_optimization_mode.currentText(),
            self.multi_region_mode.currentText(),self.performance_profiling.isChecked(),self.reaction_classification_mode.currentText(),
            self.recovery_mode.currentText(),
            resource_mode=self.resource_mode.currentText(), evidence_mode=self.evidence_mode.currentText(),
            trigger_mode=self.trigger_mode.currentText()))
        configure_cpu_libraries(self.worker.resources.mode, *self.runtime_defaults)
        self.reaction_result_history.clear()
        self.worker.workflow.connect(self.continuous_update)
        self.worker.jewel_list.connect(self.show_jewels)
        self.worker.jewel_table.connect(self.show_table)
        self.worker.event.connect(self.add_log)
        self.worker.status.connect(self.lbl_status.setText)
        self.worker.start()
        self.set_running(True)

    def continuous_update(self, payload):
        if self.sender() is not self.worker:
            return
        kind = payload['kind']
        if kind=='reaction_classification':self.show_reaction_result(payload)
        if kind=='tracking_performance':self.tracking_performance.setText(tracking_diagnostics_text(payload['data']))
        if kind=='camera_format':
            actual = payload['data']
            self.cam_res.setToolTip(actual['message'])
        if kind == 'begin':
            self.multi_region_token = payload.get('token')
            self.multi_region_status.setText('Multi-region testing: '+payload.get('acid_testing_mode',self.multi_region_mode.currentText()))
        current_multi = payload.get('token') == getattr(self,'multi_region_token',payload.get('token'))
        if kind == 'multi_region' and current_multi:
            from engines.purity.multi_region import diagnostic_text
            self.multi_region_status.setText(diagnostic_text(payload['data']))
        if kind == 'result' and current_multi and payload.get('record', {}).get('multi_region'):
            from engines.purity.multi_region import diagnostic_text
            self.multi_region_status.setText(diagnostic_text(payload['record']['multi_region']))
        if kind=='activity_status' and (current_multi or payload.get('token') is None):
            self.activity_status_label.setText(payload['message'])
        if kind=='geometry_status':
            from engines.purity.stone_geometry import diagnostic_text
            self.stone_readiness_label.setText(diagnostic_text(payload['data']))
        if 'completed' in payload:
            self.done_label.setText(' | '.join(f'J{jid} DONE' for jid in payload['completed']) or 'Completed jewels: none')
        if kind == 'storage':
            self.storage_label.setText('Storage: '+payload['message'])
        elif kind == 'hand_model':
            self.hand_model_status.setText(payload['message'])
            self.hand_model_status.setToolTip(payload.get('detail', ''))
        elif kind == 'status':
            self.acid_instruction.setText(payload['message']+(' '+payload['residue_warning'] if payload.get('residue_warning') else ''))
        elif kind == 'phase':
            prefix = f"J{payload['jewel_id']} | " if payload.get('jewel_id') is not None else ''
            if payload.get('recording_assignment') == 'PROVISIONAL':
                prefix = f"J{payload['recording_candidate_id']} (provisional) | "
            title = PHASE_TITLES.get(payload['phase'], payload['phase'])
            if payload.get('remaining') is not None:
                title += f" ({payload['remaining']:.1f} s left)"
            self.phase_label.setText(prefix+'PROCESS: '+title)
            self.acid_instruction.setText(payload['message']+(' '+payload['residue_warning'] if payload.get('residue_warning') else ''))
            if payload['phase']=='WAIT_FOR_BASELINE':
                self.before_instruction.setText('Waiting for baseline')
                self.before_preview.clear()
            elif payload['phase']=='BASELINE_UNVERIFIED':
                self.before_instruction.setText('Baseline unverified')
                self.before_preview.clear()
        elif kind == 'report':
            from html import escape
            url = QtCore.QUrl.fromLocalFile(payload['path']).toString()
            self.report_label.setText(f'<a href="{escape(url)}">Open session PDF</a>')
        elif kind == 'residue':
            labels={'PREVIOUS_ACID_VISIBLE':'Advisory only: previous acid is visible; testing continues.',
                    'PREVIOUS_ACID_UNCERTAIN':'Advisory only: previous acid clearance is uncertain; testing continues.',
                    'CHECKING_VISUAL_CLEARANCE':'Advisory only: observing previous acid; testing continues.',
                    'VISUALLY_CLEARED':'Previous acid visually cleared; chemical cleanliness is not measured.',
                    'NO_PREVIOUS_ACID':'Clear stone check: no previous acid recorded.'}
            self.acid_instruction.setText(labels.get(payload['status'],payload['status']))
        elif kind == 'baseline':
            self.before_instruction.setText('Baseline: validated' if payload.get('comparison_validated') else
                'Reference: CAPTURED'+(' — PROVISIONAL; rubbing end unconfirmed' if payload.get('reference_provisional') else ' — jewellery departure observed'))
            self.before_preview.setPixmap(QtGui.QPixmap.fromImage(to_qimage(payload['photo'])).scaled(
                360,140,QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation))
        elif kind == 'reference':
            self.before_instruction.setText('Before stone: CAPTURED '+time.strftime('%H:%M:%S', time.localtime(payload['timestamp'])))
            self.before_preview.setPixmap(QtGui.QPixmap.fromImage(to_qimage(payload['photo'])).scaled(
                360, 140, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        elif kind == 'begin':
            self.phase_label.setText('PROCESS: '+PHASE_TITLES['PICKUP'])
            self.acid_instruction.setText('Recording current pickup. Checking rubbing evidence.')
            self.before_preview.clear()
            self.before_instruction.setText('Baseline pending for current jewel')
            self.contact_preview.clear()
            self.rub_preview.clear()
            self.contact_instruction.setText('Rubbing contact: not observed')
            self.rub_instruction.setText('New rubbed mark: not yet confirmed for this recording. Acid monitoring continues.')
        elif kind == 'contact':
            self.contact_preview.setPixmap(QtGui.QPixmap.fromImage(to_qimage(payload['photo'])).scaled(
                360,150,QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation))
            label='Contact + motion confirmed' if payload['confirmed'] else 'Gold contact visible; rubbing unverified'
            self.contact_instruction.setText(label+' | '+time.strftime('%H:%M:%S',time.localtime(payload['timestamp']))
                                             +f".{int(payload['timestamp']*1000)%1000:03d}")
        elif kind == 'mask':
            image = payload['photo']
            if payload.get('stone') is not None:
                x1,y1,x2,y2 = payload['stone']
                image = image[max(0,y1-12):y2+12, max(0,x1-12):x2+12]
            self.rub_preview.setPixmap(QtGui.QPixmap.fromImage(to_qimage(image)).scaled(
                360, 180, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
            self.rub_instruction.setText('New rubbed mark: DETECTED; detection rectangle shown.'
                                         + (' Previous acid overlap: contamination possible.' if payload.get('contamination_possible') else ''))
        elif kind == 'mask_decision':
            self.rub_instruction.setText(('New rubbed mark: checking in background.' if payload.get('pending') else
                                         'New rubbed mask: '+('DETECTED' if payload['detected'] else 'NOT DETECTED')+'.')
                                         + (' Previous acid overlap: contamination possible.' if payload.get('contamination_possible') else ''))
        elif kind == 'acid_area':
            self.acid_instruction.setText('ACID VERIFIED - measuring estimated acid area; original 5-second timer continues.')
        elif kind == 'acid_detection':
            self.acid_instruction.setText('Acid candidate detected. Checking recorded frames for a usable baseline.' if payload.get('waiting_for_baseline') else
                                          'ACID VERIFIED - acid search stopped; recording 5-second reaction.' if payload['detected'] else
                                          'POSSIBLE ACID - recording now; checking movement and a persistent patch.' if payload.get('provisional') else
                                          'WAITING FOR ACID / CLEAR PATCH - freshness is advisory in the PDF.')
        elif kind == 'captured':
            if not current_multi:
                return
            self.acid_instruction.setText('Five-second reaction captured. Processing the result.' if payload.get('capture_complete', True) else
                                          'Session stopped before a complete reaction; saving available evidence.')
        elif kind == 'result' and self.worker.continuous_cycle_id is None:
            record = payload['record']
            if record.get('cycle_id') is not None and record['cycle_id']!=getattr(self.worker,'continuous_latest_token',None):
                return
            if record.get('capture_complete') and record.get('prediction') is not None:
                name = f"J{record['jewel_id']}" if record['jewel_id'] is not None else 'Unassigned test'
                candidate = recording_assignment(record)
                if candidate['recording_assignment']=='PROVISIONAL':
                    name=f"J{candidate['recording_candidate_id']} (provisional recording)"
                self.phase_label.setText(name+' DONE | '+prediction_text(record['prediction']))
                notes = [record['prediction'].get('invalid_reason')]
                if record.get('acid_target_status') == 'ACID_AT_DIFFERENT_LOCATION':
                    notes.append('New rubbing and acid are at different locations; application to this jewel mark was not verified.')
                if record.get('rub_previous_acid_overlap', 0) > 0:
                    notes.append('New rubbing overlaps previous acid; contamination possible.')
                self.acid_instruction.setText(' '.join(n for n in notes if n) or 'Acid result saved to PDF.')
            elif record.get('close_reason'):
                if record.get('acid_onset') is None:
                    outcome = {
                        'NOT_DETECTED': 'No acid detected',
                        'DETECTED_UNVERIFIED': 'Acid detected, unverified',
                        'CHECK_INCOMPLETE': 'Acid check incomplete',
                    }.get(record.get('acid_status'), 'Acid not confirmed')
                else:
                    outcome = 'Material result unavailable'
                self.phase_label.setText('FINALIZED | '+outcome)
                self.acid_instruction.setText(material_result_text(record,prediction_text)+'. Audit evidence saved.')

    def refresh_preview(self):
        worker = self.worker
        configuration = getattr(worker, 'experimental_configuration', None)
        if not getattr(configuration, 'profiling', False):
            return self._render_preview()
        with worker.resources.measure('preview_ui'):
            return self._render_preview()

    def _render_preview(self):
        worker = self.worker
        if worker is None or worker.grabber is None:
            return
        after_ts = self.preview_key[1] if self.preview_key and self.preview_key[0] == id(worker) else None
        frame, ts = worker.grabber.latest(after_ts=after_ts, copy_frame=False)
        key = (id(worker), ts)
        if frame is None or key == self.preview_key:
            if self.preview_key and self.preview_key[0]==id(worker):
                age=max(0.,time.time()-self.preview_key[1])
                if age>LIVE_RESULT_MAX_AGE_S:
                    self.video.set_feed_status(f'Camera delayed: last frame {age:.1f}s ago. Display is historical.')
            return
        self.preview_key = key
        source_shape = frame.shape
        h, w = frame.shape[:2]
        scale = min(1.0, PREVIEW_MAX_WIDTH / w, self.video.width() / w, self.video.height() / h)
        if scale < 1.0:
            frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                               interpolation=cv2.INTER_LINEAR)
        else:
            frame = frame.copy()  # Published camera frames remain immutable.
        if getattr(worker, 'simplified_trigger', False):
            frame = worker.gold_preview.render(frame, ts, source_shape=source_shape)
        frame = worker.preview.render(frame, ts, source_shape=source_shape)
        camera_age=max(0.,time.time()-ts)
        overlay=getattr(worker.preview,'overlay',None)
        tracking_age=max(0.,ts-overlay[2]) if overlay is not None else None
        if camera_age>LIVE_RESULT_MAX_AGE_S:
            self.video.set_feed_status(f'Camera delayed: last frame {camera_age:.1f}s ago. Display is historical.')
        elif tracking_age is not None and (tracking_age>LIVE_RESULT_MAX_AGE_S or
                getattr(worker.preview,'last_display_status',None)=='HISTORICAL'):
            self.video.set_feed_status(f'Tracking delayed ({tracking_age:.1f}s). Grey dashed outlines are last observations.')
        else:self.video.set_feed_status('')
        # Completed hand observations are immutable camera-coordinate landmarks.
        hand_preview = getattr(worker, 'recording_hand_preview', None)
        frame = draw_hand_preview(frame, ts, hand_preview, source_shape=source_shape)
        self.video.set_frame(to_qimage(frame), source_size=(w, h))

    def stop_worker(self):
        if self.reset_timer.isActive():
            return False  # Keep the session alive while Reset drains its evidence.
        if not self.cancel_acid_test(wait_ms=0):
            self.disconnect_timer.start()
            self.btn_conn.setEnabled(False)
            return False
        if self.drawing:
            self.finish_draw()
        if self.worker:
            monitor=getattr(self.worker,'continuous_monitor',None)
            if monitor is not None and getattr(monitor,'directory',None) is not None:self.last_session_directory=str(monitor.directory)
            self.worker.stop()
            if not self.worker.wait(0):
                self.lbl_status.setText("Finishing evidence export in background; the window remains responsive.")
                self.btn_conn.setEnabled(False)
                self.disconnect_timer.start()
                return False
            if self.rub_job is not None and not self.rub_job['future'].done():
                self.disconnect_timer.start()
                self.btn_conn.setEnabled(False)
                self.lbl_status.setText('Finishing the pending evidence image in background.')
                return False
            self.worker = None
        self.set_running(False)
        self.refresh_acid_controls()
        return True

    def finish_disconnect(self):
        if not self.stop_worker():return
        self.disconnect_timer.stop()
        self.btn_conn.setEnabled(True)
        self.lbl_status.setText('Not connected; session saving finished.')
        if self.close_after_disconnect:
            self.close_after_disconnect=False
            self.close()
        elif self.reconnect_after_disconnect:
            self.reconnect_after_disconnect=False
            self.toggle_connect()

    def show_jewels(self, lines):
        self.lbl_jewels.setText(f"Jewels: {len(lines)} detected when the stone was placed" if lines
                                else "Jewels: counted when the stone is placed")

    def show_table(self, rows):
        """J | jewel crop | Rubbed | rub spot image | Acid; a DONE row (rubbed, acid tested, put back) is green."""
        th = 70  # thumbnail height
        self.table.setRowCount(len(rows))
        for r, (jid, thumb, rubbed, rub_img, acid, done, record, pending, acid_image) in enumerate(rows):
            provisional = bool(record and record.get('recording_assignment')=='PROVISIONAL')
            bg = "#c8f0c8" if done else "transparent"
            prediction = record.get('prediction') if record else None
            result_text = (f"{ {'gold_22k': '22K GOLD', 'non_gold': 'NON-GOLD', 'invalid': 'INVALID (acid model)'}[prediction['prediction']]}\n{prediction['confidence']:.1%}"
                           if prediction else (material_result_text(record,prediction_text) if record and (acid or record.get('close_reason')) else ""))
            acid_text = "\u2714" if acid else ("Testing" if pending and self.worker and self.worker.acid_token else "Ready" if pending else "")
            if self.worker is not None and self.worker.continuous_enabled:
                acid_text = "DONE" if done else "INCOMPLETE" if record and record.get("close_reason") and not record.get("prediction") else "Saved" if acid else ("Recording" if pending else "Processing" if record else "")
            if record and record.get('acid_onset') is not None and not prediction:acid_text='DETECTED'
            rubbing_text = record.get('rubbing_status', '') if record else ("\u2714" if rubbed else "")
            if record and record.get('rub_photo_source')=='CLEAR_STONE_FALLBACK':
                rubbing_text='Rub mark\nnot confirmed'
            elif record and record.get('rub_photo_source')=='GRIP_TRIGGER_FALLBACK':
                rubbing_text=record.get('rubbing_display_label', rubbing_text)
            if provisional:
                acid_text = 'Provisional\n'+('Recording' if pending else 'Detected' if record.get('acid_onset') is not None else 'Saved' if record.get('close_reason') else 'Processing')
                if result_text:
                    result_text = 'Candidate recording\n'+result_text
            identity = ('Unassigned' if jid is None else f"J{jid}") + ('\nPROVISIONAL' if provisional else '')
            if jid is None and record and record.get('recording_candidate_ids'):
                names = ', '.join(f'J{candidate}' for candidate in record['recording_candidate_ids'])
                identity = f'Possible {names}' if provisional else f'Unassigned\n{names}'
            for c, text in ((0, identity), (2, rubbing_text), (4, acid_text), (5, result_text)):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                if c:
                    item.setForeground(QtGui.QColor(0, 150, 0))
                if (c==2 and record and not rubbed) or (c==4 and acid_text in ('INCOMPLETE','DETECTED')) or (c==5 and record and not prediction):
                    item.setForeground(QtGui.QColor(180,110,0))
                if done:
                    item.setBackground(QtGui.QColor(200, 240, 200))
                if c == 5 and record:
                    item.setToolTip(material_result_text(record,prediction_text)+f"\nCapture: {record.get('record_path','')}")
                    if prediction and prediction['prediction'] == 'invalid':
                        item.setForeground(QtGui.QColor(180, 110, 0))
                    elif prediction and prediction['prediction'] == 'non_gold':
                        item.setForeground(QtGui.QColor(190, 30, 30))
                if provisional:
                    item.setForeground(QtGui.QColor(180,110,0))
                    item.setToolTip('Candidate recording only; jewel identity remains unconfirmed.\nCapture: '+record.get('record_path',''))
                if record and record.get('record_path'):
                    item.setData(QtCore.Qt.UserRole,record['record_path'])
                    item.setToolTip(item.toolTip()+'\nDouble-click to open the recording folder.')
                self.table.setItem(r, c, item)
            for c, img in ((1, thumb), (3, rub_img), (6, acid_image)):
                lbl = QtWidgets.QLabel()
                lbl.setAlignment(QtCore.Qt.AlignCenter)
                lbl.setStyleSheet(f"background: {bg};")
                if img is not None and img.size:
                    pix = QtGui.QPixmap.fromImage(to_qimage(img))
                    lbl.setPixmap(pix.scaled(110, th, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
                    lbl.setToolTip(f"J{jid} " + ("as captured" if c == 1 else "pH paper / acid region" if c == 6 else "photo captured when rubbing was confirmed"))
                    if c==1 and (jid is None or record and record.get('jewel_photo_source')=='GRIP_TRIGGER_FALLBACK'):
                        lbl.setToolTip('Grip-trigger image; jewel segmentation unavailable. Identity is unchanged.')
                    elif c==3 and record and record.get('rub_photo_source')=='CLEAR_STONE_FALLBACK':
                        lbl.setToolTip('Stone photo after hand clearance. Rub mark not confirmed.')
                else:
                    lbl.setText("" if c == 1 else "-")
                self.table.setCellWidget(r, c, lbl)
            self.table.setRowHeight(r, max(th+6,130 if provisional else 110) if record and not prediction and record.get('acid_onset') is not None else th+6)
        self.refresh_acid_controls()

    def open_table_recording(self, row, column):
        item=self.table.item(row,column)
        path=item.data(QtCore.Qt.UserRole) if item is not None else None
        if path:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(os.path.dirname(os.path.abspath(path))))

    def current_rub_key(self):
        worker = self.worker
        if worker is None:
            return None
        return (id(worker), worker.acid_batch_id, worker.rub_cycle_id, worker.flow_revision)

    def sync_rub_cycle(self):
        key = self.current_rub_key()
        if key != self.rub_cycle_key:
            self.rub_cycle_key = key
            self.rub_cycle = RubCycle(self.rub_models) if key is not None else None
            self.rub_cleanup = (StoneCleanup(self.rub_models, self.acid_models)
                                if self.worker is not None and self.worker.stone_cleanup_pending else None)
            self.auto_gate = self.auto_gate_key = self.auto_hold = None
            self.rub_display_result = None
            self.rub_preview.clear()
            self.rub_instruction.setText(
                "Clean and dry the stone, then uncover it. Waiting to save the next reference."
                if self.rub_cleanup is not None else
                "Keep hands and jewellery off the stone while its reference is captured.")
        return self.rub_cycle

    def show_rub_result(self, result):
        self.rub_instruction.setText(result['message'])
        self.rub_display_result = result
        self.refresh_rub_preview()

    def existing_rub_marks_changed(self, enabled):
        self.chk_existing_rub_marks.setText(f"Show existing rub marks ({'ON' if enabled else 'OFF'})")
        self.refresh_rub_preview()

    def refresh_rub_preview(self):
        result = self.rub_display_result
        if result is None:
            self.rub_preview.clear()
            return
        image = render_rub_preview(result, self.chk_existing_rub_marks.isChecked())
        if image is None:
            self.rub_preview.clear()
            return
        pix = QtGui.QPixmap.fromImage(to_qimage(image))
        self.rub_preview.setPixmap(pix.scaled(480, 200, QtCore.Qt.KeepAspectRatio,
                                             QtCore.Qt.SmoothTransformation))

    def rub_guidance_tick(self):
        if self.worker is not None and self.worker.continuous_enabled:
            return
        job = self.rub_job
        if job is not None and job['future'].done():
            self.rub_job = None
            valid = (not job.get('cancelled') and job['owner'] is self.worker
                     and job['key'] == self.current_rub_key())
            if valid:
                try:
                    value = job['future'].result()
                    if job['kind'] in ('before', 'cleanup'):
                        self.show_rub_result(value)
                        with self.worker.lock:
                            self.worker.rub_reference_ready = value['status'] == 'READY'
                            if job['kind'] == 'cleanup' and value['status'] == 'READY':
                                self.worker.stone_cleanup_pending = False
                        if value['status'] != 'WAIT_FOR_CLEANUP':
                            self.add_log(value['message'], 'info')
                    else:
                        result, target = value
                        self.worker.set_new_rub_target(job['jewel_id'], target)
                        self.show_rub_result(result)
                        self.add_log(f"J{job['jewel_id']}: new-rub mask confirmed; acid must be inside its ROI", 'info')
                        self.launch_acid_test(job['ph_enabled'], job['duration'], job['grade'], auto_test=job.get('auto_test', False))
                except Exception as exc:
                    if job['kind'] == 'cleanup' and self.rub_cleanup is not None:
                        self.rub_cleanup.waiting("Cleanup check could not complete; waiting to retry.")
                    self.rub_instruction.setText(str(exc))
                    self.add_log(f"Rubbing photo check: {exc}", 'info')
            self.refresh_acid_controls()
        cycle = self.sync_rub_cycle()
        worker = self.worker
        if (worker is not None and worker.stone_cleanup_pending
                and self.rub_job is None and self.acid_thread is None):
            self.capture_cleanup_reference()
        elif (cycle is not None and self.rub_job is None and self.acid_thread is None
                and not cycle.attempted and worker.acid_pending_id is None
                and worker.grabber is not None and worker.stone_box() is not None):
            self.capture_rub_reference()
        self.auto_test_tick()

    def capture_rub_reference(self, manual=False):
        worker = self.worker
        if (worker is None or self.rub_job is not None or self.acid_thread is not None
                or worker.acid_pending_id is not None or worker.grabber is None):
            return
        if worker.stone_cleanup_pending:
            self.rub_instruction.setText("Finish cleaning and uncover the stone. Its reference will be captured automatically.")
            return
        if manual:
            with worker.lock:
                worker.invalidate_rub_reference(keep_cycle=True)
        cycle = self.sync_rub_cycle()
        frame, ts = worker.grabber.latest()
        if frame is None or time.time()-ts > STREAM_TIMEOUT_S or worker.stone_box() is None:
            self.rub_instruction.setText("Expose the stone and restore a fresh camera frame before capturing.")
            return
        if worker.stone is not None and worker.stone.model is not None:
            self.rub_models.use_stone_model(worker.stone.model, worker.roi)
        cycle.attempted = True
        self.rub_instruction.setText("Saving the starting marks. Keep hands and jewellery off the stone.")
        self.rub_job = dict(kind='before', owner=worker, key=self.current_rub_key(),
                            future=self.rub_pool.submit(cycle.before, frame))
        self.refresh_acid_controls()

    def capture_cleanup_reference(self):
        worker, cleanup, cycle = self.worker, self.rub_cleanup, self.rub_cycle
        if (worker is None or cleanup is None or cycle is None or worker.grabber is None
                or self.rub_job is not None or self.acid_thread is not None):
            return
        frame, ts = worker.grabber.latest()
        if frame is None or not 0 <= time.time()-ts <= .75:
            self.rub_instruction.setText("Waiting for fresh camera frames after cleaning.")
            cleanup.waiting(self.rub_instruction.text())
            self.refresh_acid_controls()
            return
        if cleanup.last_ts is not None and ts <= cleanup.last_ts:
            return
        if worker.stone is not None and worker.stone.model is not None:
            self.rub_models.use_stone_model(worker.stone.model, worker.roi)
        self.rub_job = dict(kind='cleanup', owner=worker, key=self.current_rub_key(),
                            future=self.rub_pool.submit(lambda image: cleanup.before(cycle, image, ts), frame))
        self.refresh_acid_controls()

    def new_rub_target_ready(self, payload):
        if self.current_acid_payload(payload):
            self.worker.update_acid_target(payload)

    def auto_test_changed(self, enabled):
        self.chk_auto_test.setText("Automatic tests (ON)" if enabled else "Automatic tests (OFF)")
        self.auto_gate = self.auto_gate_key = self.auto_hold = None
        if enabled:
            self.acid_error_message = None
        self.refresh_acid_controls()

    def auto_test_tick(self):
        worker, cycle = self.worker, self.rub_cycle
        if (not self.chk_auto_test.isChecked() or worker is None or cycle is None
                or self.rub_job is not None or self.acid_thread is not None
                or worker.mode != "LOCKED" or not worker.rub_reference_ready
                or worker.acid_pending_id is None or worker.acid_token is not None):
            return
        key = (self.current_rub_key(), worker.acid_pending_id)
        if self.auto_hold == key:
            return
        with worker.lock:
            tr = next((tr for tr in worker.tracks if tr.id == worker.acid_pending_id), None)
            if tr is None or not tr.rubbed or tr.acid_done:
                return
            center = getattr(tr, 'pos', None)
            center = None if center is None else np.asarray(center, float).copy()
            detected = getattr(tr, 'det_seen', 0.)
            box = getattr(tr, 'det_box', None)
            state = getattr(tr, 'state', None)
            target = getattr(tr, 'new_rub_target', None)
            stone = target.stone if target is not None else cycle.stone
            stone_visible = target is not None or worker.stone_box() is not None
            roi = None if worker.roi is None else worker.roi.copy()
        if stone is None or worker.grabber is None:
            return
        frame, ts = worker.grabber.latest()
        if frame is None or not 0 <= time.time()-ts <= .75:
            return
        visible = (center is not None and state == "OK" and 0 <= time.time()-detected <= .75)
        if visible:
            x, y = map(float, center)
            visible = not (stone[0] <= x <= stone[2] and stone[1] <= y <= stone[3])
            if roi is not None and cv2.pointPolygonTest(roi, (x, y), False) < 0:
                visible = False
        if self.auto_gate_key != key:
            if not visible or not stone_visible:
                self.acid_instruction.setText(f"J{worker.acid_pending_id}: return this jewel to the bench and keep the stone visible. Acid OFF.")
                return
            tolerance = 8. if box is None else max(6., .03*np.linalg.norm(np.asarray(box[2:])-box[:2]))
            self.auto_gate = StoneSettling(stone, center_tolerance=tolerance)
            self.auto_gate_key = key
        if self.auto_gate.update(frame, ts, visible=visible and stone_visible, center=center):
            self.add_log(f"J{worker.acid_pending_id} returned; jewel and stone settled for 2 seconds. Starting automatic test.", "info")
            self.start_acid_test(automatic=True)
        elif not self.auto_gate.latched:
            message = (f"J{worker.acid_pending_id}: return this jewel to the bench, outside the stone."
                       if not visible else
                       f"J{worker.acid_pending_id}: settling {self.auto_gate.elapsed:.1f}/2.0 s; keep jewel and stone still.")
            self.acid_instruction.setText(message + " Acid OFF.")
        else:
            self.acid_instruction.setText("The automatic photo check needs a retry. Clear the stone and move/return the jewel to retry automatically, or use Start.")

    def ph_verification_changed(self, enabled):
        self.chk_ph_verification.setText("pH verification (ON)" if enabled else "pH verification (OFF)")
        self.refresh_acid_controls()

    def refresh_acid_controls(self):
        if self.worker is not None and self.worker.continuous_enabled:
            return
        pending = self.worker.acid_pending_id if self.worker else None
        busy = self.acid_thread is not None or (
            self.rub_job is not None and self.rub_job['kind'] != 'cleanup')
        self.btn_start_acid.setText(f"Start acid test for J{pending}" if pending is not None else "Rub a jewel to enable acid test")
        self.btn_start_acid.setEnabled(pending is not None and not busy)
        cleaning = self.worker is not None and self.worker.stone_cleanup_pending
        self.btn_rub_reference.setEnabled(self.worker is not None and pending is None and not busy and not cleaning)
        waiting = (busy and self.worker is not None and self.acid_owner is self.worker
                   and self.acid_ui_token == self.worker.acid_token
                   and self.acid_logged_phase == 'WAIT_FOR_STONE_READY')
        self.btn_stone_ready.setEnabled(waiting)
        self.btn_cancel_acid.setEnabled(self.acid_thread is not None or (
            self.rub_job is not None and self.rub_job['kind'] == 'after' and not self.rub_job.get('cancelled')))
        self.acid_duration.setEnabled(not busy)
        self.acid_grade.setEnabled(not busy)
        self.chk_ph_verification.setEnabled(not busy)
        self.chk_auto_test.setEnabled(not busy)
        if cleaning:
            self.acid_instruction.setText("Next jewel paused: " + self.rub_instruction.text())
        elif pending is not None and not busy and self.acid_error_message:
            self.acid_instruction.setText(self.acid_error_message)
        elif pending is not None and not busy:
            ph_step = "verify pH paper, then " if self.chk_ph_verification.isChecked() else ""
            if self.chk_auto_test.isChecked():
                if self.auto_hold == (self.current_rub_key(), pending):
                    self.acid_instruction.setText(f"Automatic testing paused for J{pending}. Use Start to retry, or switch Automatic tests OFF and ON to resume.")
                else:
                    self.acid_instruction.setText(f"J{pending} rubbed. Return it to the bench and keep it and the stone still for 2 seconds; testing starts automatically. Acid OFF.")
            else:
                self.acid_instruction.setText(f"J{pending} rubbed. Click Start, {ph_step}click Ready for stone test. Apply acid only at NOW APPLY ACID.")
        elif not busy and self.worker is not None and not self.worker.rub_reference_ready:
            if self.rub_display_result is not None and self.rub_display_result['status'] == 'CLEAN_THE_STONE':
                self.acid_instruction.setText(self.rub_display_result['message'])
            else:
                self.acid_instruction.setText("Wait for the before-rubbing reference. Keep acid OFF the stone.")
        elif not busy:
            self.acid_instruction.setText("Rub a jewel on the stone. " + (
                "Verify fresh pH paper for every jewel." if self.chk_ph_verification.isChecked() else "pH verification is OFF."))

    def start_acid_test(self, automatic=False):
        if self.worker is None or self.acid_thread is not None or self.rub_job is not None:
            return
        worker = self.worker
        if not automatic:
            self.auto_hold = None
        tr = next((tr for tr in worker.tracks if tr.id == worker.acid_pending_id), None)
        if tr is None:
            return
        if getattr(tr, 'new_rub_target', None) is not None:
            self.launch_acid_test()
            return
        cycle = self.sync_rub_cycle()
        if not worker.rub_reference_ready or cycle is None or cycle.before_result is None:
            self.rub_instruction.setText("A before-rubbing reference is required. Reset and capture it before rubbing.")
            return
        frame, ts = worker.grabber.latest()
        if frame is None or time.time()-ts > STREAM_TIMEOUT_S:
            self.rub_instruction.setText("Camera frame is unavailable; restore the feed and retry.")
            return
        self.rub_instruction.setText("Checking the new rub mark. Keep hands away and acid OFF the stone.")
        self.rub_job = dict(kind='after', owner=worker, key=self.current_rub_key(), jewel_id=tr.id,
                            auto_test=self.chk_auto_test.isChecked(), ph_enabled=self.chk_ph_verification.isChecked(),
                            duration=self.acid_duration.value(), grade=self.acid_grade.text().strip(),
                            future=self.rub_pool.submit(cycle.after, frame))
        self.refresh_acid_controls()

    def launch_acid_test(self, ph_enabled=None, duration=None, grade=None, auto_test=None):
        if self.worker is None or self.acid_thread is not None:
            return
        self.acid_error_message = None
        self.acid_logged_phase = None
        try:
            context = self.worker.begin_acid_test(ph_verification_enabled=(
                self.chk_ph_verification.isChecked() if ph_enabled is None else ph_enabled))
            context["auto_test"] = self.chk_auto_test.isChecked() if auto_test is None else auto_test
            thread = AcidTestThread(context, self.acid_duration.value() if duration is None else duration,
                                    self.acid_grade.text().strip() if grade is None else grade, models=self.acid_models)
        except Exception as exc:
            self.auto_hold = (self.current_rub_key(), self.worker.acid_pending_id)
            if self.worker.acid_token:
                self.worker.fail_acid_test(self.worker.acid_token, str(exc))
            self.acid_instruction.setText(str(exc))
            return
        self.acid_thread, self.acid_owner = thread, self.worker
        self.acid_ui_token = context['token']
        thread.progress.connect(self.acid_progress)
        thread.crop_ready.connect(self.show_acid_crop)
        thread.target_ready.connect(self.new_rub_target_ready)
        thread.completed.connect(self.acid_completed)
        thread.failed.connect(self.acid_failed)
        thread.finished.connect(self.acid_thread_finished)
        thread.finished.connect(thread.deleteLater)
        stage = "loading pH-paper verification..." if context['ph_verification_enabled'] else "pH verification OFF; preparing stone readiness..."
        self.acid_instruction.setText(f"J{context['jewel_id']}: {stage}")
        self.refresh_acid_controls()
        thread.start()

    def ready_for_stone_test(self):
        if (self.acid_thread is None or not self.btn_stone_ready.isEnabled()
                or self.acid_owner is not self.worker or self.worker is None
                or self.acid_ui_token != self.worker.acid_token):
            return
        if self.acid_thread.confirm_stone_ready():
            self.acid_logged_phase = 'STONE_READY'
            self.btn_stone_ready.setEnabled(False)
            self.acid_instruction.setText("Stone test confirmed. Keep paper/hands away; wait for the baseline and NOW APPLY ACID.")

    def current_acid_payload(self, payload):
        return (self.worker is not None and self.worker is self.acid_owner
                and payload['token'] == self.acid_ui_token
                and payload['token'] == self.worker.acid_token)

    def acid_progress(self, payload):
        if self.current_acid_payload(payload):
            self.acid_instruction.setText(f"J{payload['jewel_id']}: {payload['message']}")
            phase = payload.get('phase')
            if phase != self.acid_logged_phase:
                self.acid_logged_phase = phase
                detail = f" | {payload['model_path']}" if payload.get('model_path') else ""
                self.add_log(f"J{payload['jewel_id']} {phase}: {payload['message']}{detail}", "info")
            self.refresh_acid_controls()

    def show_acid_crop(self, payload):
        if not self.current_acid_payload(payload) or not self.worker.update_acid_crop(payload):
            return
        # Update this thumbnail only; don't rebuild all table rows every frame.
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.text() == f"J{payload['jewel_id']}":
                label = self.table.cellWidget(row, 6)
                if label is not None:
                    pix = QtGui.QPixmap.fromImage(to_qimage(payload['crop']))
                    label.setPixmap(pix.scaled(110, 70, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
                    label.setToolTip(f"J{payload['jewel_id']} " + ("pH paper" if payload.get("kind") == "ph_paper" else "acid region"))
                break

    def acid_completed(self, payload):
        if self.current_acid_payload(payload) and self.worker.finish_acid_test(payload):
            prediction = payload['result']['prediction']
            label = {'gold_22k': '22K GOLD', 'non_gold': 'NON-GOLD', 'invalid': 'INVALID (acid model)'}[prediction['prediction']]
            self.acid_instruction.setText(f"J{payload['jewel_id']}: {label} ({prediction['confidence']:.1%}). Clean and dry the stone. The next reference will be captured after it is uncovered and still.")

    def acid_failed(self, payload):
        if self.current_acid_payload(payload):
            self.acid_logged_phase = None
            self.auto_hold = (self.current_rub_key(), self.worker.acid_pending_id)
            self.btn_stone_ready.setEnabled(False)
            self.acid_error_message = f"J{payload['jewel_id']}: {payload['message']}. Retry when ready."
            if payload.get('traceback'):
                write_log(f"ACID ERROR J{payload['jewel_id']}  {payload['traceback']}")
            self.worker.fail_acid_test(payload['token'], payload['message'])
            self.acid_instruction.setText(self.acid_error_message)

    def acid_thread_finished(self):
        if self.sender() is self.acid_thread:
            self.acid_thread = self.acid_owner = None
            self.acid_ui_token = None
            self.refresh_acid_controls()

    def cancel_acid_test(self, wait_ms=15000):
        if self.worker is not None and self.worker.acid_pending_id is not None:
            self.auto_hold = (self.current_rub_key(), self.worker.acid_pending_id)
        if self.rub_job is not None:
            self.rub_job['cancelled'] = True
            self.rub_job['future'].cancel()
        thread = self.acid_thread
        if thread is not None:
            thread.cancel()
            if not thread.wait(wait_ms):
                self.acid_instruction.setText("Stopping acid test; please wait...")
                return False
            if self.acid_owner is self.worker and self.worker:
                self.worker.fail_acid_test(self.acid_ui_token, "Acid test cancelled")
            self.acid_thread = self.acid_owner = None
            self.acid_ui_token = None
            self.refresh_acid_controls()
        return True

    def rearm(self):
        if self.packet_stage.active:
            self.packet_stage.reset()
            return
        if not self.worker:
            return
        if self.worker.continuous_enabled:
            if self.reset_timer.isActive():
                return
            if self.drawing:
                self.finish_draw()
            if self.rub_job is not None:
                self.rub_job['cancelled'] = True
                self.rub_job['future'].cancel()
            if self.acid_thread is not None:
                self.acid_thread.cancel()
            # Stop requests are immediate. Poll completion through Qt so the
            # window stays responsive while native work and evidence drain.
            self.reset_timer.start()
            self.worker.stop()
            for control in (self.btn_reset, self.btn_conn, self.cam_mode,
                            self.btn_roi, self.btn_stone, self.btn_test,
                            self.btn_clear, self.btn_af):
                control.setEnabled(False)
            self.lbl_status.setText("Resetting: releasing the camera...")
            return
        if not self.cancel_acid_test():
            return
        self.acid_error_message = None
        self.worker.arm()
        self.refresh_acid_controls()
        self.add_log("Re-armed: lay the jewels in the ROI, then place the touchstone", "info")

    def finish_reset(self):
        worker = self.worker
        if worker is not None and worker.isRunning() and not worker.packet_capture_stopped.is_set():
            self.lbl_status.setText("Resetting: releasing the camera...")
            return
        if self.acid_thread is not None and self.acid_thread.isRunning():
            return
        self.reset_timer.stop()
        self.cancel_acid_test()  # Any acid thread has already finished.
        if worker is not None and worker.isRunning():
            self.retiring_workers.append(worker)
            for signal, target in ((worker.status,self.lbl_status.setText),
                                   (worker.jewel_list,self.show_jewels),(worker.jewel_table,self.show_table)):
                try:signal.disconnect(target)
                except TypeError:pass
            worker.finished.connect(self._reap_retiring_workers,QtCore.Qt.QueuedConnection)
            self._reap_retiring_workers()
        self.worker = None
        self.set_running(False)
        self.cam_mode.setEnabled(True)
        self.btn_conn.setEnabled(True)
        self.btn_af.setEnabled(True)
        self.refresh_acid_controls()
        self.toggle_connect()

    def _reap_retiring_workers(self):
        self.retiring_workers=[worker for worker in self.retiring_workers if worker.isRunning()]
        if self.close_after_disconnect and self.worker is None and not self.retiring_workers:
            QtCore.QTimer.singleShot(0,self.close)

    # ---- events / alarm ----
    def add_log(self, msg, level):
        item = QtWidgets.QListWidgetItem(f"{time.strftime('%H:%M:%S')}  {msg}")
        if level == "alert":
            item.setForeground(QtGui.QColor("#e53935"))
            self.beep_until = time.time() + ALERT_BEEP_S
            if not self.beep_timer.isActive():
                beep()
                self.beep_timer.start(600)
        self.log.insertItem(0, item)
        if msg.startswith("Anti-flicker"):  # read-back / live check into the open settings window
            self.af_last = msg
            if self.af_dialog is not None and self.af_dialog.isVisible():
                self.af_dialog.readback.setText(msg)
        write_log(f"{level.upper():5}  {msg}")

    def beep_tick(self):
        if time.time() < self.beep_until:
            beep()
        else:
            self.beep_timer.stop()

    def closeEvent(self, e):
        if self.comparison_process.state()!=QtCore.QProcess.NotRunning:
            self.tracking_performance.setText('Wait for the recorded comparison to finish before closing.')
            e.ignore();return
        if not self.packet_stage.close():
            e.ignore()
            return
        if self.stop_worker():
            self._reap_retiring_workers()
            if self.retiring_workers:
                self.close_after_disconnect=True
                self.lbl_status.setText('Finishing previous session evidence...')
                e.ignore()
                return
            self.packet_stage.timer.stop()
            self.rub_timer.stop()
            self.rub_pool.shutdown(wait=True, cancel_futures=True)
            self.rub_models.close()
            e.accept()
        else:
            self.close_after_disconnect=True
            e.ignore()


def write_log(line):
    """Events also go to jewel_guard.log next to the app (the .exe has no console)."""
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n")
    except OSError:
        pass


def log_crash(kind, value, tb):
    import traceback
    write_log("CRASH  " + "".join(traceback.format_exception(kind, value, tb)))
    sys.__excepthook__(kind, value, tb)


def main():
    sys.excepthook = log_crash
    write_log(f"START  Jewel Guard | app={os.path.abspath(__file__)} | python={sys.executable} | continuous capture")
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow(auto_connect=False)
    w.resize(1280, 760)
    w.show()
    return app.exec_()

if __name__ == "__main__":
    sys.exit(main())
