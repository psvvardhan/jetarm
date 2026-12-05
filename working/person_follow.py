#!/usr/bin/env python3
"""
person_follow.py - detect people with the camera, remember one person, and turn
the JetArm base to follow that person, inside safe limits.

How it works
  1. DETECT   every frame, find people (YOLOv8n on the GPU, or OpenCV's built-in
              HOG detector as a no-download fallback).
  2. REMEMBER "enroll": stand in front of the camera, ~8 frames of your clothing
              colours (upper body + lower body HSV histograms) are averaged and
              saved to data/person.npz (and a crop to data/person.jpg).
              It is loaded again on the next start.
  3. FOLLOW   each frame, the detected person that best matches the saved colours
              is the target. The base servo (id 1) turns so the target stays in the
              middle of the image. Speed, range and "lost person" behaviour are
              all limited (see the FOLLOWING block below).

Limits you should know about: matching is by clothing colour, not by face, so two
people in similar clothes can be swapped, and strong lighting changes lower the
match score. Tune MATCH_THRESHOLD with --show (it prints the score per person).

Setup
    python3 -c "import cv2"                 # the JetArm image already has OpenCV
    pip3 install ultralytics                # only for --detector yolo (first run
                                            # downloads yolov8n.pt; then offline)

The camera: on the JetArm it is a ROS topic, /depth_cam/rgb/image_raw (the default),
so the camera driver node must be running - start it the same way you did when your
color_speaker.py worked. Check what is available with:
    python3 person_follow.py --list-cameras

Try it (nothing moves unless you pass --live):
    sudo systemctl stop start_app_node.service           # the stock app clashes with the camera
    python3 person_follow.py --launch-camera --detector hog --show --enroll   # no downloads
    python3 person_follow.py --launch-camera --show --enroll                  # YOLO
    # arm moving (start `ros2 launch sdk jetarm_sdk.launch.py` in another terminal first):
    python3 person_follow.py --launch-camera --show --live
        keys in the window:  s save person | f follow on/off | x forget | q quit
    --launch-camera starts (and later stops) `ros2 launch peripherals depth_camera.launch.py`
    for you; leave it out if you already started the driver yourself.

Direction of the turn: with --live the script first turns the base a little and watches
which way the picture moves, then picks the right direction by itself (--pan-sign auto).
If that cannot be measured (blank wall, camera not on the arm) it will NOT steer; give
--pan-sign 1 or --pan-sign -1 yourself (swap if the arm turns away from you).

Inside jetarm_buddy.py it is switched on with --follow.
"""

import argparse
import importlib
import logging
import os
import shutil
import threading
import time
from glob import glob
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("follow")

# ----------------------------- configuration -----------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"
PERSON_FILE = DATA_DIR / "person.npz"
PERSON_IMAGE = DATA_DIR / "person.jpg"

# Camera
# The JetArm camera is a ROS topic (no /dev/video*). Same topic your color_speaker.py uses.
DEFAULT_ROS_TOPIC = "/depth_cam/rgb/image_raw"
CAMERA = (
    "ros:" + DEFAULT_ROS_TOPIC
)  # or "auto" (USB camera, else the topic), an index, /dev/videoN
FRAME_W, FRAME_H = 640, 480
CAPTURE_BACKEND = (
    cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
)  # DirectShow on Windows

# Detector
DETECTOR = "yolo"  # "yolo" or "hog"
YOLO_MODEL = "yolov8n.pt"
YOLO_IMGSZ = 320  # smaller = faster
YOLO_CONF = 0.45
TRACK_MIN_HEIGHT = 0.20  # ignore people shorter than this fraction of the frame
ENROLL_MIN_HEIGHT = (
    0.35  # the person being saved must be at least this big (close enough)
)

# Remembering a person
ENROLL_FRAMES = 8  # frames averaged into the saved signature
ENROLL_TIMEOUT = 8.0  # give up if no clear person appears for this long (s)
V_WEIGHT = 0.3  # weight of the brightness histogram next to hue/saturation
MATCH_THRESHOLD = 0.55  # colour similarity (-1..1) needed to call someone "the person"
CONTINUITY_THRESHOLD = 0.35  # lower bar if the box is where the person just was...
CONTINUITY_IOU = 0.30  # ...overlap needed for that
# (upper-body weight, lower-body weight) used when comparing signatures
REGIONS = (
    (0.20, 0.80, 0.15, 0.50, 0.6),  # x from, x to, y from, y to, weight (torso)
    (0.20, 0.80, 0.55, 0.95, 0.4),
)  # legs

# FOLLOWING (servo positions are 0-1000, 500 = centre, ~0.24 deg per unit)
PAN_SERVO = 1  # base rotation
PAN_SIGN = 1  # default direction, used with --pan-sign 1/-1 or in a dry run
PAN_CAL_STEP = 40  # servo units the base turns to measure the direction (~10 deg)
PAN_CAL_MIN_SHIFT = 4.0  # picture must move at least this many pixels (at 320 px width)
PAN_MIN = 250  # hard limits for the base (about +/-60 deg around 500)
PAN_MAX = 750
PAN_KP = 220.0  # servo units per second per unit of image error (-1..1)
PAN_MAX_SPEED = 160.0  # servo units per second (~38 deg/s) - never faster than this
PAN_DEADBAND = 0.08  # ignore errors smaller than this (fraction of half the image)
SEND_DURATION = 0.15  # glide time of each small servo command (s)
LOST_HOLD = 1.5  # person not seen: hold position this long (s)
LOST_HOME = 6.0  # ...then glide back to the home position

# ------------------------------------------------------------------------


# -------------------------------- detectors --------------------------------


class YoloDetector:
    """Ultralytics YOLO, person class only. Returns (x1, y1, x2, y2, conf) boxes."""

    def __init__(self, model=YOLO_MODEL, imgsz=YOLO_IMGSZ, conf=YOLO_CONF):
        from ultralytics import YOLO
        import torch

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        log.info("Loading YOLO '%s' on %s...", model, self.device)
        self.model = YOLO(model)
        self.imgsz, self.conf = imgsz, conf
        self.detect(np.zeros((FRAME_H, FRAME_W, 3), np.uint8))  # warm-up

    def detect(self, frame):
        res = self.model.predict(
            frame,
            classes=[0],
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            out.append((x1, y1, x2, y2, float(b.conf[0])))
        return out


class HogDetector:
    """OpenCV's built-in people detector: nothing to download, but slower and less accurate."""

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = 320.0 / w if w > 320 else 1.0
        small = (
            cv2.resize(frame, (int(w * scale), int(h * scale)))
            if scale != 1.0
            else frame
        )
        rects, weights = self.hog.detectMultiScale(
            small, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        out = []
        for (x, y, rw, rh), wt in zip(rects, np.ravel(weights)):
            if wt < 0.5:
                continue
            out.append(
                (
                    int(x / scale),
                    int(y / scale),
                    int((x + rw) / scale),
                    int((y + rh) / scale),
                    float(wt),
                )
            )
        return out


def make_detector(kind=DETECTOR, yolo_model=YOLO_MODEL):
    if kind == "hog":
        return HogDetector()
    try:
        return YoloDetector(yolo_model)
    except Exception as e:  # ultralytics/torch missing, model not downloaded, ...
        log.warning(
            "YOLO is not available (%s) - using the OpenCV HOG detector instead. "
            "(HOG needs the whole person in view, about 2-3 m away.)",
            e,
        )
        return HogDetector()


# ----------------------------- appearance matching -----------------------------


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def signature(frame, box):
    """Colour fingerprint of a person box: array (regions x bins), or None if unusable."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box[:4]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 40:
        return None
    parts = []
    for fx1, fx2, fy1, fy2, _w in REGIONS:
        crop = frame[
            int(y1 + fy1 * bh) : int(y1 + fy2 * bh),
            int(x1 + fx1 * bw) : int(x1 + fx2 * bw),
        ]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
        v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        hs /= max(float(hs.sum()), 1e-6)
        v /= max(float(v.sum()), 1e-6)
        parts.append(np.concatenate([hs, v * V_WEIGHT]))
    return np.stack(parts).astype(np.float32)


def similarity(sig_a, sig_b):
    """Weighted histogram correlation, about -1 (different) .. 1 (same)."""
    s = 0.0
    for i, region in enumerate(REGIONS):
        s += region[4] * cv2.compareHist(sig_a[i], sig_b[i], cv2.HISTCMP_CORREL)
    return float(s)


# ---------------------------------- camera ----------------------------------


def _camera_hint():
    if os.name == "nt":
        return (
            "Close other apps that use the webcam (Teams, Zoom, Camera app), check Windows "
            "camera privacy settings, or try --camera 1."
        )
    devs = sorted(glob("/dev/video*"))
    ros = (
        "Or use --camera ros:/your/image/topic (find it with: ros2 topic list | grep -i image; "
        "the camera driver node must be running)."
    )
    if not devs:
        return (
            "No /dev/video* devices exist, so the camera is not detected. Check the USB cable, "
            "then run `lsusb` and `dmesg | tail`. " + ros
        )
    return (
        f"Found {', '.join(devs)} but none gave a picture. Another program probably holds the "
        "camera (check: sudo fuser -v /dev/video*), or your user is not in the 'video' group "
        "(check: groups). " + ros
    )


def _open_v4l2(src, width, height, mjpg):
    """Open a V4L2 camera and make sure it really delivers frames, else None."""
    cap = cv2.VideoCapture(
        src, CAPTURE_BACKEND
    )  # explicit backend: skips OpenCV's probe
    if not cap.isOpened():
        cap.release()
        return None
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(20):
        ok, f = cap.read()
        if ok and f is not None and f.size:
            return cap
        time.sleep(0.05)
    cap.release()
    return None


def probe_cameras(max_index=16):
    """Try every /dev/videoN: returns [(index, opened, got_color_frame, (w, h) or None)]."""
    found = []
    for i in range(max_index):
        if os.name != "nt" and not Path(f"/dev/video{i}").exists():
            continue
        cap = cv2.VideoCapture(i, CAPTURE_BACKEND)
        opened, color, size = cap.isOpened(), False, None
        if opened:
            for _ in range(10):
                ok, f = cap.read()
                if ok and f is not None and f.size:
                    color = f.ndim == 3 and f.shape[2] == 3
                    size = (f.shape[1], f.shape[0])
                    break
                time.sleep(0.05)
        cap.release()
        found.append((i, opened, color, size))
    return found


def pick_camera():
    """First /dev/videoN that gives a colour picture (as a string index)."""
    for i, _opened, color, size in probe_cameras():
        if color:
            log.info("Using camera index %d (%dx%d)", i, size[0], size[1])
            return str(i)
    raise RuntimeError("No working camera found. " + _camera_hint())


class Camera:
    """V4L2/USB camera. Reads in a background thread and keeps only the newest frame."""

    def __init__(self, source="0", width=FRAME_W, height=FRAME_H):
        src = int(source) if str(source).isdigit() else source
        self.cap = None
        for mjpg in (True, False):  # some cameras refuse MJPG: retry without
            self.cap = _open_v4l2(src, width, height, mjpg)
            if self.cap:
                break
        if not self.cap:
            raise RuntimeError(f"Cannot open camera {source!r}. " + _camera_hint())
        self.ok = True
        self._lock = threading.Lock()
        self._frame, self._seq = None, 0
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        fails = 0
        while not self._stop.is_set():
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                if fails > 100:
                    self.ok = False
                    return
                time.sleep(0.02)
                continue
            fails = 0
            with self._lock:
                self._frame, self._seq = f, self._seq + 1

    def read(self, last_seq):
        """(frame, seq) if there is a newer frame than last_seq, else (None, last_seq)."""
        with self._lock:
            if self._frame is None or self._seq == last_seq:
                return None, last_seq
            return self._frame, self._seq

    def close(self):
        self._stop.set()
        time.sleep(0.05)
        self.cap.release()


def image_msg_to_bgr(msg):
    """sensor_msgs/Image -> BGR numpy array (no cv_bridge needed)."""
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(msg.encoding)
    if ch is None:
        raise ValueError(
            f"unsupported image encoding {msg.encoding!r} "
            "(need rgb8, bgr8, rgba8, bgra8 or mono8)"
        )
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    arr = arr[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    if msg.encoding == "bgr8":
        return arr.copy()
    code = {
        "rgb8": cv2.COLOR_RGB2BGR,
        "rgba8": cv2.COLOR_RGBA2BGR,
        "bgra8": cv2.COLOR_BGRA2BGR,
        "mono8": cv2.COLOR_GRAY2BGR,
    }[msg.encoding]
    return cv2.cvtColor(arr, code)


class RosCamera:
    """Pictures from a ROS 2 image topic, e.g. ros:/depth_cam/rgb/image_raw (the JetArm camera).

    Uses cv_bridge like color_speaker.py; if cv_bridge is missing or fails, a built-in
    converter handles rgb8 / bgr8 / rgba8 / bgra8 / mono8.
    """

    def __init__(self, topic, wait=8.0):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        self.topic = topic
        self._rclpy = rclpy
        self._owns_rclpy = not rclpy.ok()  # the Arm may have initialised rclpy already
        if self._owns_rclpy:
            rclpy.init()
        try:
            from cv_bridge import CvBridge

            self._bridge = CvBridge()
        except Exception:
            self._bridge = None
        self.node = rclpy.create_node("jetarm_follow_camera")
        self.sub = self.node.create_subscription(
            Image, topic, self._on_image, qos_profile_sensor_data
        )
        self.ok = True
        self._bad = 0
        self._warned = False
        self._lock = threading.Lock()
        self._frame, self._seq = None, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        t0 = time.monotonic()
        while self._seq == 0 and time.monotonic() - t0 < wait:
            time.sleep(0.05)
        if self._seq == 0:
            try:
                listed = topic in [n for n, _t in self.node.get_topic_names_and_types()]
            except Exception:
                listed = False
            self.close()
            if listed:
                why = "The topic exists but sends no pictures (is the camera node still starting?)."
            else:
                why = (
                    "That topic does not exist, so the camera driver node is not running. "
                    "Start it the same way you did when color_speaker.py worked "
                    "(on Hiwonder robots it is usually `ros2 launch peripherals "
                    "depth_camera.launch.py` - press TAB after `ros2 launch peripherals` to "
                    "see the real names), and note that stopping start_app_node.service "
                    "can also stop the camera."
                )
            raise RuntimeError(
                f"No images on {topic} after {wait:.0f} s. {why} "
                "Check with: ros2 topic list | grep -i depth_cam"
            )

    def _spin(self):
        from rclpy.executors import SingleThreadedExecutor

        ex = SingleThreadedExecutor()
        ex.add_node(self.node)
        while not self._stop.is_set():
            ex.spin_once(timeout_sec=0.1)

    def _convert(self, msg):
        if self._bridge is not None:
            try:
                return self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as e:
                log.warning("cv_bridge failed (%s) - using the built-in converter", e)
                self._bridge = None
        return image_msg_to_bgr(msg)

    def _on_image(self, msg):
        try:
            f = self._convert(msg)
        except Exception as e:
            self._bad += 1
            if not self._warned:
                self._warned = True
                log.error("Cannot read camera pictures: %s", e)
            if self._bad > 30:
                self.ok = False
            return
        self._bad = 0
        with self._lock:
            self._frame, self._seq = f, self._seq + 1

    def read(self, last_seq):
        with self._lock:
            if self._frame is None or self._seq == last_seq:
                return None, last_seq
            return self._frame, self._seq

    def close(self):
        self._stop.set()
        self._thread.join(1.0)  # stop spinning before destroying the node
        for fn in (
            lambda: self.node.destroy_subscription(self.sub),
            self.node.destroy_node,
        ):
            try:
                fn()
            except Exception:
                pass
        if self._owns_rclpy:
            try:
                if self._rclpy.ok():
                    self._rclpy.shutdown()
            except Exception:
                pass


def list_ros_image_topics(wait=2.0):
    """Names of ROS image topics currently published, or None if rclpy is not available."""
    try:
        import rclpy
    except ImportError:
        return None
    owns = not rclpy.ok()
    if owns:
        rclpy.init()
    node = rclpy.create_node("jetarm_follow_probe")
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:  # give discovery a moment
            rclpy.spin_once(node, timeout_sec=0.1)
        return sorted(
            n
            for n, types in node.get_topic_names_and_types()
            if "sensor_msgs/msg/Image" in types
        )
    finally:
        node.destroy_node()
        if owns and rclpy.ok():
            rclpy.shutdown()


def open_camera(source=CAMERA, wait=8.0):
    """ "auto", an index, a /dev/videoN path, or "ros:/topic"."""
    s = str(source)
    if s.startswith("ros:"):
        return RosCamera(s[4:], wait)
    if s == "auto":
        try:
            s = pick_camera()
        except RuntimeError:
            log.info("No USB camera - using the ROS topic %s", DEFAULT_ROS_TOPIC)
            return RosCamera(DEFAULT_ROS_TOPIC, wait)
    return Camera(s)


# ------------------------------- camera driver -------------------------------

LAUNCH_CMD = ["ros2", "launch", "peripherals", "depth_camera.launch.py"]
STOCK_SERVICE = "start_app_node.service"
DRIVER_LOG = Path(__file__).resolve().parent / "camera_driver.log"
DRIVER_START_WAIT = 40.0  # the driver takes ~25 s before the first picture


class CameraDriver:
    """Starts `ros2 launch peripherals depth_camera.launch.py` and stops it again (same as
    camera_test.py --launch-camera). Output goes to camera_driver.log."""

    def __init__(self):
        import signal
        import subprocess

        self._signal, self._sp = signal, subprocess
        r = (
            subprocess.run(
                ["systemctl", "is-active", STOCK_SERVICE],
                capture_output=True,
                text=True,
                check=False,
            )
            if shutil.which("systemctl")
            else None
        )
        if r is not None and r.stdout.strip() == "active":
            raise RuntimeError(
                f"{STOCK_SERVICE} is running and clashes with the camera "
                f"driver. Stop it first:  sudo systemctl stop {STOCK_SERVICE}"
            )
        # a leftover driver container from an earlier run blocks a clean start
        subprocess.run(["pkill", "-f", "__ns:=/depth_cam"], check=False)
        time.sleep(1.0)
        log.info(
            "Starting the camera driver: %s  (output: %s)",
            " ".join(LAUNCH_CMD),
            DRIVER_LOG,
        )
        self.proc = subprocess.Popen(
            LAUNCH_CMD,
            stdout=open(DRIVER_LOG, "ab"),
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        if self.proc.poll() is not None:
            return
        log.info("Stopping the camera driver...")
        for sig, wait in (
            (self._signal.SIGINT, 8),
            (self._signal.SIGTERM, 4),
            (self._signal.SIGKILL, 2),
        ):
            try:
                os.killpg(os.getpgid(self.proc.pid), sig)
            except ProcessLookupError:
                return
            try:
                self.proc.wait(wait)
                return
            except self._sp.TimeoutExpired:
                continue


# --------------------------------- follower ---------------------------------


class Follower:
    """Detect -> remember -> follow. Call run() (blocking) or start() (background thread).

    arm       object with send({servo_id: position}, duration) (the Arm class), or None
    paused    callable -> True while something else is moving the arm (e.g. a wave)
    on_event  callable(name) for "enrolled" / "enroll_failed"
    """

    def __init__(
        self,
        arm,
        detector,
        camera=CAMERA,
        home_pan=500,
        stop=None,
        paused=lambda: False,
        on_event=None,
        show=False,
        pan_sign="auto",
        camera_wait=8.0,
    ):
        self.arm, self.detector, self.camera = arm, detector, camera
        self.camera_wait = camera_wait
        # pan_sign: 1 / -1 = fixed, "auto" = measure it at start (only when the arm is live)
        self.pan_sign = (
            PAN_SIGN if pan_sign in ("auto", None) else (1 if int(pan_sign) > 0 else -1)
        )
        self.auto_sign = (
            pan_sign in ("auto", None)
            and bool(arm)
            and not getattr(arm, "dry_run", False)
        )
        self.steer_ok = True
        self.home_pan = float(home_pan)
        self.stop = stop or threading.Event()
        self.paused, self.on_event, self.show = paused, on_event, show
        self.following = False
        self.target_sig = None
        self._enroll_req = threading.Event()
        self._scores = {}
        self._last_limit_log = 0.0
        self._thread = None
        if PERSON_FILE.exists():
            try:
                self.target_sig = np.load(PERSON_FILE)["sig"].astype(np.float32)
                self.following = True
                log.info("Loaded saved person from %s - following is ON", PERSON_FILE)
            except Exception as e:
                log.warning("Could not load %s (%s)", PERSON_FILE, e)

    # ---- controls (safe to call from other threads) ----
    def request_enroll(self):
        log.info("Enroll requested: stand in front of the camera and stay still")
        self._enroll_req.set()

    def forget(self):
        self.target_sig = None
        self.following = False
        self._enroll_req.clear()
        for p in (PERSON_FILE, PERSON_IMAGE):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        log.info("Forgot the saved person")

    def set_following(self, on):
        """Returns False if asked to follow but nobody is saved yet."""
        if on and self.target_sig is None:
            log.warning("No saved person yet - enroll first")
            return False
        self.following = bool(on)
        log.info("Following %s", "ON" if self.following else "OFF")
        return True

    def toggle_following(self):
        self.set_following(not self.following)

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def join(self, timeout=3.0):
        if self._thread:
            self._thread.join(timeout)

    # ---- internals ----
    def _emit(self, event):
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:
                log.exception("on_event failed")

    def _send(self, pan, duration):
        if not self.arm:
            log.debug("[no arm] pan -> %d", pan)
            return
        try:
            self.arm.send({PAN_SERVO: int(round(pan))}, duration)
        except Exception:
            log.exception("Could not move the arm - following switched off")
            self.following = False

    def _find_target(self, frame, people, last_box):
        """Best match for the saved person among the detected people."""
        best, best_sim, best_score = None, 0.0, -1.0
        self._scores = {}
        for b in people:
            sig = signature(frame, b)
            if sig is None:
                continue
            sim = similarity(self.target_sig, sig)
            ov = iou(b, last_box) if last_box else 0.0
            self._scores[id(b)] = sim
            if sim >= MATCH_THRESHOLD or (
                ov >= CONTINUITY_IOU and sim >= CONTINUITY_THRESHOLD
            ):
                score = sim + 0.5 * ov
                if score > best_score:
                    best, best_sim, best_score = b, sim, score
        return best, best_sim

    def _steer(self, pan, box, width, dt):
        """Turn the base towards the box, within speed and range limits."""
        err = ((box[0] + box[2]) / 2.0 - width / 2.0) / (
            width / 2.0
        )  # -1 left .. +1 right
        if abs(err) < PAN_DEADBAND or not self.steer_ok:
            return pan
        speed = max(-PAN_MAX_SPEED, min(PAN_MAX_SPEED, self.pan_sign * PAN_KP * err))
        new = max(PAN_MIN, min(PAN_MAX, pan + speed * dt))
        if int(new) != int(pan):
            self._send(new, SEND_DURATION)
        elif time.monotonic() - self._last_limit_log > 2.0:
            self._last_limit_log = time.monotonic()
            log.info("At the pan limit (%d) - the person is out of reach", pan)
        return new

    def _newest(self, cam, seq, timeout=2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout and not self.stop.is_set():
            f, s = cam.read(seq)
            if f is not None:
                return f, s
            time.sleep(0.02)
        return None, seq

    def calibrate_pan(self, cam, seq):
        """Turn the base a little, see which way the picture moves, and set pan_sign.

        Picture content moving LEFT when the base value goes up means the base turns
        the camera right, so a person on the right is brought to the centre by +1.
        Returns the new frame counter.
        """
        home = self.home_pan
        log.info(
            "Checking the turn direction: the base will turn a little (keep the view still)..."
        )
        f0, seq = self._newest(cam, seq)
        self._send(home + PAN_CAL_STEP, 0.6)
        time.sleep(1.3)
        f1, seq = self._newest(cam, seq)
        self._send(home, 0.6)
        time.sleep(0.9)
        if f0 is None or f1 is None:
            self.steer_ok = False
            log.error("Direction check failed: no pictures. Steering is OFF.")
            return seq

        def prep(f):
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (320, int(g.shape[0] * 320 / g.shape[1])))
            return g.astype(np.float32)

        g0, g1 = prep(f0), prep(f1)
        win = cv2.createHanningWindow((g0.shape[1], g0.shape[0]), cv2.CV_32F)
        (dx, _dy), resp = cv2.phaseCorrelate(g0, g1, win)
        log.info(
            "Picture moved %.1f px (confidence %.2f) for +%d servo units",
            dx,
            resp,
            PAN_CAL_STEP,
        )
        if abs(dx) < PAN_CAL_MIN_SHIFT or resp < 0.05:
            self.steer_ok = False
            log.error(
                "Could not tell the turn direction (the picture barely moved, or the scene "
                "has too little detail / the camera is not mounted on the arm). Steering "
                "is OFF. Point at a textured scene, or give --pan-sign 1 or --pan-sign -1."
            )
            return seq
        self.pan_sign = 1 if dx < 0 else -1
        self.steer_ok = True
        log.info("Turn direction measured: PAN_SIGN = %d", self.pan_sign)
        return seq

    def _finish_enroll(self, frame, box, acc):
        self.target_sig = np.mean(acc, axis=0).astype(np.float32)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(PERSON_FILE, sig=self.target_sig)
        H, W = frame.shape[:2]
        crop = frame[max(0, box[1]) : min(H, box[3]), max(0, box[0]) : min(W, box[2])]
        if crop.size:
            cv2.imwrite(str(PERSON_IMAGE), crop)
        self.following = True
        self._enroll_req.clear()
        log.info("Saved person to %s - following is ON", PERSON_FILE)
        self._emit("enrolled")

    def _draw(self, frame, people, target, pan, enrolling):
        vis = frame.copy()
        for b in people:
            colour = (0, 255, 0) if b is target else (0, 200, 255)
            cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), colour, 2)
            if id(b) in self._scores:
                cv2.putText(
                    vis,
                    f"{self._scores[id(b)]:.2f}",
                    (b[0] + 4, b[1] + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    colour,
                    2,
                )
        state = (
            "ENROLLING" if enrolling else ("FOLLOWING" if self.following else "IDLE")
        )
        cv2.putText(
            vis,
            f"{state}  pan={int(pan)}  [s]ave [f]ollow [x]forget [q]uit",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.imshow("jetarm follow", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("s"):
            self.request_enroll()
        elif k == ord("f"):
            self.toggle_following()
        elif k == ord("x"):
            self.forget()
        return k != ord("q")

    def run(self):
        try:
            self._run()
        except Exception:
            log.exception("Person following crashed - it is now off")
            self.following = False

    def _run(self):
        try:
            cam = open_camera(self.camera, self.camera_wait)
        except Exception as e:
            log.error("%s", e)
            return
        log.info("Camera ready")
        seq = 0
        pan = self.home_pan
        last_box, last_seen = None, 0.0
        last_t = time.monotonic()
        was_paused = False
        enroll_acc, enroll_box, enroll_start = [], None, 0.0
        try:
            if self.auto_sign:
                while self.paused() and not self.stop.is_set():
                    time.sleep(0.2)
                seq = self.calibrate_pan(cam, seq)
                last_t = time.monotonic()
            while not self.stop.is_set():
                frame, seq = cam.read(seq)
                if frame is None:
                    if not cam.ok:
                        log.error("Camera stopped delivering frames")
                        break
                    time.sleep(0.01)
                    continue
                now = time.monotonic()
                dt = min(0.25, now - last_t)
                last_t = now
                H, W = frame.shape[:2]

                if self.paused():  # another action owns the arm right now
                    was_paused = True
                    continue
                if was_paused:  # that action ended at the home pose
                    was_paused = False
                    pan, last_box = self.home_pan, None
                    log.info("Arm action finished - resuming")

                enrolling = self._enroll_req.is_set()
                if not (enrolling or self.following or self.show):
                    time.sleep(0.05)  # nothing to do: save the GPU
                    continue

                people = [
                    b
                    for b in self.detector.detect(frame)
                    if (b[3] - b[1]) >= TRACK_MIN_HEIGHT * H
                ]
                target, self._scores = None, {}

                if enrolling:
                    if not enroll_start:
                        enroll_start, enroll_acc, enroll_box = now, [], None
                    big = [b for b in people if (b[3] - b[1]) >= ENROLL_MIN_HEIGHT * H]
                    if big:
                        cand = max(big, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                        if enroll_box is not None and iou(cand, enroll_box) < 0.3:
                            enroll_acc = []  # someone else stepped in: start over
                        sig = signature(frame, cand)
                        if sig is not None:
                            enroll_acc.append(sig)
                            enroll_box = cand
                    if len(enroll_acc) >= ENROLL_FRAMES:
                        self._finish_enroll(frame, enroll_box, enroll_acc)
                        last_box, last_seen = enroll_box, now
                        enroll_acc, enroll_box, enroll_start = [], None, 0.0
                    elif now - enroll_start > ENROLL_TIMEOUT:
                        self._enroll_req.clear()
                        enroll_acc, enroll_box, enroll_start = [], None, 0.0
                        log.warning("Enroll timed out - no clear person in view")
                        self._emit("enroll_failed")
                else:
                    enroll_acc, enroll_box, enroll_start = [], None, 0.0
                    if self.target_sig is not None:
                        target, sim = self._find_target(frame, people, last_box)
                        if target is not None:
                            last_box, last_seen = target, now
                            if self.following:
                                pan = self._steer(pan, target, W, dt)
                        else:
                            lost = now - last_seen
                            if lost > LOST_HOLD:
                                last_box = None  # stop trusting the old position
                            if (
                                self.following
                                and last_seen
                                and lost > LOST_HOME
                                and abs(pan - self.home_pan) > 1
                            ):
                                pan = self.home_pan
                                self._send(pan, 1.5)
                                log.info(
                                    "Lost the person - returning to the home position"
                                )

                if self.show and not self._draw(frame, people, target, pan, enrolling):
                    self.stop.set()
        finally:
            cam.close()
            if self.show:
                cv2.destroyAllWindows()


# ----------------------------------- main -----------------------------------


def main():
    ap = argparse.ArgumentParser(description="Detect, remember and follow a person")
    ap.add_argument(
        "--camera",
        default=CAMERA,
        help='"auto", an index, /dev/videoN, or ros:/image/topic (default: %(default)s)',
    )
    ap.add_argument(
        "--list-cameras",
        action="store_true",
        help="test every /dev/videoN, say which ones give a picture, and exit",
    )
    ap.add_argument("--detector", choices=["yolo", "hog"], default=DETECTOR)
    ap.add_argument("--yolo-model", default=YOLO_MODEL)
    ap.add_argument(
        "--show", action="store_true", help="show a window (needs a display)"
    )
    ap.add_argument(
        "--enroll", action="store_true", help="start by saving the person in view"
    )
    ap.add_argument(
        "--live", action="store_true", help="really move the arm (default: log only)"
    )
    ap.add_argument(
        "--launch-camera",
        action="store_true",
        help="start the camera driver (ros2 launch peripherals depth_camera.launch.py) "
        "and stop it at the end",
    )
    ap.add_argument(
        "--pan-sign",
        default="auto",
        choices=["auto", "1", "-1"],
        help="which way the base turns towards the person; auto = measure it "
        "(default: %(default)s)",
    )
    ap.add_argument(
        "--arm-module",
        default="jetarm_buddy",
        help="module that defines the Arm class (default: %(default)s)",
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.list_cameras:
        topics = list_ros_image_topics()
        if topics is None:
            print("ROS image topics: rclpy not available (source your ROS setup first)")
        elif topics:
            print("ROS image topics (use --camera ros:<topic>):")
            for t in topics:
                print("   ", t)
        else:
            print(
                "ROS image topics: none published - the camera driver node is not running"
            )
        rows = probe_cameras()
        if not rows:
            print(
                "No /dev/video* devices found (normal on the JetArm: its camera is a ROS topic)."
            )
        for i, opened, color, size in rows:
            if color:
                print(
                    f"/dev/video{i}: OK, colour picture {size[0]}x{size[1]}  -> --camera {i}"
                )
            elif opened:
                print(
                    f"/dev/video{i}: opens but no colour picture (depth or metadata stream?)"
                )
            else:
                print(f"/dev/video{i}: cannot open (busy or no permission)")
        return

    if args.show and "DISPLAY" not in os.environ:
        os.environ["DISPLAY"] = ":0"  # show the window on the robot's own screen

    driver = None
    if args.launch_camera:
        try:
            driver = CameraDriver()
        except RuntimeError as e:
            log.error("%s", e)
            return
    arm = None
    if args.live:
        mod = importlib.import_module(args.arm_module)
        try:
            arm = mod.Arm(False, "rclpy")
            arm.go_rest()
        except Exception:
            if driver:
                driver.stop()
            raise
        home = mod.REST_POSE[PAN_SERVO]
    else:
        log.info("DRY RUN: the arm will not move (add --live)")
        home = 500

    f = Follower(
        arm,
        make_detector(args.detector, args.yolo_model),
        args.camera,
        home_pan=home,
        show=args.show,
        pan_sign=args.pan_sign,
        camera_wait=DRIVER_START_WAIT if driver else 8.0,
    )
    if args.enroll:
        f.request_enroll()
    try:
        f.run()
    except KeyboardInterrupt:
        pass
    finally:
        f.stop.set()
        try:
            if arm:
                try:
                    arm.go_off()
                finally:
                    arm.close()
        finally:
            if driver:
                driver.stop()


if __name__ == "__main__":
    main()
