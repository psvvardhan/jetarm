#!/usr/bin/env python3
"""
jetarm_show.py - roadshow add-on for JetArm Buddy (needs jetarm_buddy.py and person_follow.py
in the same folder; jetarm_buddy.py must be called exactly that).

What it adds on top of your working buddy
  1. FACE RECOGNITION   OpenCV YuNet (detector) + SFace (recogniser). Much better than HOG.
                        Press r (or say "register me"): robot takes 6 photos, you TYPE the
                        name in the terminal, it saves photos + face fingerprints in data/faces/.
                        When that person returns the robot greets them BY NAME.
  2. HAND GESTURES      MediaPipe Hands: 1,2,3,4,5 fingers, closed fist, thumbs up, OK/super.
                        Each one gets a funny spoken reaction + a small arm move.
  3. FOLLOW FACE        say "follow me" (or key f): the base turns to keep your face centred.
                        It locks onto YOUR face, so other people walking past do not steal it.
  4. FOLLOW FINGER      show 1 finger and say "follow me" / "follow my hand" (or key k):
                        base + shoulder + elbow + wrist move TOGETHER in one servo message so
                        the arm tracks your finger left/right/up/down.
  5. STOP               say "stop", press s, or HOLD A CLOSED FIST for 1.5 s (works in a noisy hall).

One-time setup (with internet):
    pip3 install mediapipe                        # hand gestures (optional: --no-hands skips it)
    python3 jetarm_show.py --download-models      # face models into ./models (~40 MB)

Check things step by step:
    python3 jetarm_show.py --test models                                  # 1. libraries + models
    python3 jetarm_show.py --test vision --launch-camera --show           # 2. camera, faces, hands (arm+voice OFF)
    python3 jetarm_show.py --launch-camera --show                         # 3. everything, arm DRY RUN
    python3 jetarm_show.py --launch-camera --show --live                  # 4. arm really moves

Same preparation as before for 3-4:
    sudo systemctl stop start_app_node.service
    ros2 launch sdk jetarm_sdk.launch.py          # terminal 1
    python3 jetarm_show.py ...                    # terminal 2
"""

import argparse
import logging
import os
import queue
import random
import re
import shutil
import sys
import threading
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty

import cv2
import numpy as np

import jet_arm_buddy_new as jb
import person_follow as pf

# Use only the local HuggingFace cache: no network calls when Kokoro loads.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

log = logging.getLogger("show")

# ----------------------------- configuration -----------------------------

HERE = Path(__file__).resolve().parent
FACES_DIR = HERE / "data" / "faces"
PEOPLE_LIST = FACES_DIR / "people.txt"
MODEL_DIR = HERE / "models"
YUNET_FILE = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_FILE = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    YUNET_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx",
    SFACE_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx",
}

# Registering a person
ENROLL_PHOTOS = 6  # photos taken
ENROLL_MIN_PHOTOS = 4  # accept the registration if at least this many were good
ENROLL_GAP = 0.9  # seconds between photos
ENROLL_MIN_FACE = (
    90  # face must be at least this wide (pixels at 640 px) = stand closer
)
FACE_MIN_SCORE = 0.85  # detector confidence needed for a registration photo

# Recognising
MATCH_THRESHOLD = (
    0.36  # cosine similarity to call a face "known" (raise if strangers get names)
)
MIN_ID_FACE = 60  # ignore faces narrower than this (pixels)
MIN_GREET_FACE = 70  # greet only people this close
GREET_COOLDOWN = 120.0  # seconds before greeting the same known person again
UNKNOWN_COOLDOWN = 45.0  # seconds between greetings of strangers
UNKNOWN_SEEN_FOR = 1.5  # stranger must stay in view this long before the robot greets
LOCK_MATCH = 0.40  # face-follow: similarity needed to re-find the locked person
LOCK_SWAP = 0.12  # face-follow: below this the tracked box is a different person

# Hand gestures
MIN_HAND_PX = 40  # wrist-to-knuckle length in pixels; smaller = hand too far, ignored
FINGER_RATIO = 1.25  # finger counts as "up" if tip is this much farther from wrist than its middle joint
GESTURE_VOTES = 7  # a gesture must win this many of the last 10 frames
GESTURE_GAP = 3.0  # minimum seconds between two reactions
GESTURE_HOLD = {
    "1": 2.5
}  # seconds a gesture must be held before the robot reacts. 1 finger waits
# longer so "follow my finger" is heard and wins over "One finger!"
FIST_STOP_SECONDS = 1.5  # hold a fist this long while following = stop

# Following (pan limits/speeds come from person_follow.py)
TILT_FOR_FACE = False  # True = face-follow also nods up/down (more fun, more movement)
# Finger follow. "lift" runs -1..+1 and 0 = exactly REST_POSE. Up/down moves servos 3 and 4
# TOGETHER (and optionally 2); left/right moves servo 1. Every update sends all of them in ONE
# message, so they move in sync. LIFT_DELTA = how far each servo moves at lift=+1 (arm up);
# lift=-1 moves the opposite way. Make these smaller if the arm reaches too far.
LIFT_DELTA = {2: 0, 3: 120, 4: 70}
LIFT_MIN, LIFT_MAX = -1.0, 1.0
LIFT_KP = 1.0  # lift units per second per unit of image error
LIFT_MAX_SPEED = 0.45  # lift units per second in finger follow (lower = slower)
HAND_PAN_KP = 160.0  # base servo units per second per unit of image error
HAND_PAN_SPEED = 110.0  # base servo units per second, maximum (lower = slower)
HAND_DEADBAND = (
    0.06  # ignore finger offsets smaller than this (fraction of half the image)
)
HAND_START_LIFT = 0.0  # finger follow starts exactly at REST_POSE
LIFT_CAL_STEP = 0.5
SEND_DURATION = 0.2  # glide time of each small servo message (s)
HAND_SEND_DURATION = 0.3  # longer glide in finger follow = smoother, slower motion
HAND_SMOOTH = 0.5  # weight of the newest fingertip position (lower = smoother, laggier)
FACE_GIVEUP = 25.0  # face-follow: leave the mode after losing the person this long
HAND_GIVEUP = 20.0

READY_LINE = "Hello! I am JetArm. I can recognise faces and read your hand signs. Show me your fingers!"

GREET_KNOWN = [
    "Hello {name}! Welcome back. It is wonderful to see you again.",
    "Hi {name}! Great to see you. I remembered you!",
    "Welcome back, {name}! I never forget a face.",
]
GREET_UNKNOWN = [
    "Hello there! Welcome to our stall. I am JetArm. I do not think we have met.",
    "Hi! Welcome to the roadshow. I am JetArm. Come closer and say hello!",
    "Hello and welcome! I would love to learn your name.",
]
GREETWORD = {
    "hello": "Hello",
    "morning": "Good morning",
    "afternoon": "Good afternoon",
    "evening": "Good evening",
}

# gesture -> (spoken lines, arm move). Edit the lines freely.
REACTIONS = {
    "1": (
        [
            "One finger! You are number one!",
            "I see one finger. Are you pointing at the best robot in the room?",
            "One! The loneliest number, but a great start.",
        ],
        "updown",
    ),
    "2": (
        [
            "Two fingers! Peace and love!",
            "Victory! Or is that a bunny? Either way, two!",
            "Two! Double the fun.",
        ],
        "leftright",
    ),
    "3": (
        [
            "Three! Hat trick! Hip hip hooray!",
            "Three fingers! That is my favourite number, after four.",
        ],
        "wrist",
    ),
    "4": (
        [
            "Four! So close to a high five. Just one more finger please!",
            "Four fingers! Did you lose one in the robot factory?",
        ],
        "clap",
    ),
    "5": (
        [
            "Five! High five! Wave back at me!",
            "Five fingers! A perfect hand. I am jealous, I only have a gripper.",
        ],
        "sway",
    ),
    "fist": (
        [
            "Whoa, a closed fist! Please do not punch me, I am only a friendly robot.",
            "A fist! Is it fist bump time? Sorry, my hand is a gripper.",
        ],
        "lean",
    ),
    "thumbs_up": (
        [
            "Thumbs up! Thank you, you made my circuits happy!",
            "Thumbs up! I give you a thumbs up too, if I had a thumb.",
        ],
        "yes",
    ),
    "ok": (
        [
            "Super! Okay okay okay! You are super too!",
            "Perfect sign! Everything is awesome!",
        ],
        "wiggle",
    ),
}

# ------------------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX
HELP = (
    "Keys: r register face | l list people | d delete person | f follow face | k follow finger | "
    "s stop | p flip pan | v flip tilt | h hello | j joke | b bye | ? help | q quit"
)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def clean_name(s):
    return re.sub(r"[^A-Za-z0-9 _-]", "", s or "").strip()[:30]


# ------------------------------ model download ------------------------------


def download_models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for path, url in MODEL_URLS.items():
        if path.exists() and path.stat().st_size > 50_000:
            print(f"OK   {path.name} already there")
            continue
        print(f"Downloading {path.name} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f)
        except Exception as e:
            print(f"FAIL {path.name}: {e}")
            ok = False
            continue
        if path.stat().st_size < 50_000:
            print(
                f"FAIL {path.name}: file too small (not a real model). Download by hand:\n     wget -O {path} {url}"
            )
            ok = False
        else:
            print(f"OK   {path.name} ({path.stat().st_size // 1024} KB)")
    print("Models ready." if ok else "Some models are missing - see messages above.")


# --------------------------------- face engine ---------------------------------


class FaceEngine:
    """YuNet detector + SFace recogniser (both built into OpenCV >= 4.5.4 / 4.8)."""

    can_recognize = True

    def __init__(self):
        if not hasattr(cv2, "FaceDetectorYN_create") or not hasattr(
            cv2, "FaceRecognizerSF_create"
        ):
            raise RuntimeError(
                f"OpenCV {cv2.__version__} has no YuNet/SFace support (need 4.8+)"
            )
        for p in (YUNET_FILE, SFACE_FILE):
            if not p.exists():
                raise RuntimeError(
                    f"{p.name} missing - run: python3 jetarm_show.py --download-models"
                )
        self.det = cv2.FaceDetectorYN_create(
            str(YUNET_FILE), "", (640, 480), 0.8, 0.3, 5000
        )
        self.rec = cv2.FaceRecognizerSF_create(str(SFACE_FILE), "")
        self.rec_lock = threading.Lock()

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(frame)
        return [] if faces is None else [np.asarray(f, np.float32) for f in faces]

    def embed(self, frame, row):
        with self.rec_lock:
            aligned = self.rec.alignCrop(frame, row)
            f = self.rec.feature(aligned)
        f = np.asarray(f, np.float32).flatten()
        return f / (float(np.linalg.norm(f)) + 1e-9)


class HaarEngine:
    """Fallback: detects faces only (no names). Used if YuNet/SFace cannot load."""

    can_recognize = False

    def __init__(self):
        self.cc = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect(self, frame):
        h, w = frame.shape[:2]
        s = 320.0 / w
        gray = cv2.cvtColor(cv2.resize(frame, (320, int(h * s))), cv2.COLOR_BGR2GRAY)
        out = []
        for x, y, fw, fh in self.cc.detectMultiScale(gray, 1.15, 5, minSize=(30, 30)):
            row = np.zeros(15, np.float32)
            row[:4] = (x / s, y / s, fw / s, fh / s)
            row[14] = 0.9
            out.append(row)
        return out

    def embed(self, frame, row):
        return None


def make_engine():
    try:
        e = FaceEngine()
        log.info("Face engine: YuNet + SFace (names ON)")
        return e
    except Exception as e:
        log.warning("Face recognition OFF: %s", e)
        log.warning("Falling back to plain face detection (no names).")
        return HaarEngine()


# ------------------------------------ face DB ------------------------------------


class FaceDB:
    """data/faces/<Name>/001.jpg ... + emb.npy (face fingerprints) + people.txt list."""

    def __init__(self, directory):
        self.dir = directory
        self.people = {}
        self.lock = threading.Lock()
        self.dir.mkdir(parents=True, exist_ok=True)
        for d in sorted(self.dir.iterdir()):
            f = d / "emb.npy"
            if d.is_dir() and f.exists():
                try:
                    self.people[d.name] = np.load(f).astype(np.float32)
                except Exception as e:
                    log.warning("Could not load %s (%s)", f, e)
        log.info(
            "Known people: %s",
            ", ".join(self.people) or "(none yet - press r to register)",
        )

    def photos(self, name):
        return len(list((self.dir / name).glob("*.jpg")))

    def add(self, name, images, embs):
        d = self.dir / name
        d.mkdir(parents=True, exist_ok=True)
        start = self.photos(name)
        for i, img in enumerate(images):
            cv2.imwrite(str(d / f"{start + i + 1:03d}.jpg"), img)
        arr = np.vstack(embs).astype(np.float32)
        with self.lock:
            if name in self.people:
                arr = np.vstack([self.people[name], arr])
            np.save(d / "emb.npy", arr)
            self.people[name] = arr
        self._write_list()

    def remove(self, name):
        with self.lock:
            self.people.pop(name, None)
        shutil.rmtree(self.dir / name, ignore_errors=True)
        self._write_list()

    def _write_list(self):
        lines = [f"{n} | {self.photos(n)} photos" for n in sorted(self.people)]
        PEOPLE_LIST.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )

    def identify(self, emb):
        """(name or None, similarity)."""
        best, best_s = None, -1.0
        with self.lock:
            items = list(self.people.items())
        for name, arr in items:
            sims = np.sort(arr @ emb)
            s = float(
                sims[-2:].mean()
            )  # mean of the 2 best photos: one lucky photo is not enough
            if s > best_s:
                best, best_s = name, s
        return (
            (best, best_s)
            if best is not None and best_s >= MATCH_THRESHOLD
            else (None, best_s)
        )


# ---------------------------------- hand tracker ----------------------------------


class HandTracker:
    def __init__(self):
        import mediapipe as mp

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.connections = list(mp.solutions.hands.HAND_CONNECTIONS)

    def process(self, frame):
        """21 landmarks as pixel coordinates (21x2), or None."""
        H, W = frame.shape[:2]
        small = cv2.resize(frame, (384, int(H * 384 / W))) if W > 384 else frame
        res = self.hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0].landmark
        return np.array([(p.x * W, p.y * H) for p in lm], np.float32)

    def draw(self, vis, pts):
        for a, b in self.connections:
            cv2.line(
                vis,
                tuple(int(v) for v in pts[a]),
                tuple(int(v) for v in pts[b]),
                (255, 255, 0),
                2,
            )
        for p in pts:
            cv2.circle(vis, (int(p[0]), int(p[1])), 3, (0, 0, 255), -1)


def classify_hand(p):
    """-> (label, hand size px). label: '1'..'5', 'fist', 'thumbs_up', 'ok' or None."""

    def d(a, b):
        return float(np.linalg.norm(p[a] - p[b]))

    size = d(0, 9)
    if size < MIN_HAND_PX:
        return None, size
    up = {}
    for name, tip, pip in (
        ("index", 8, 6),
        ("middle", 12, 10),
        ("ring", 16, 14),
        ("pinky", 20, 18),
    ):
        up[name] = d(tip, 0) > d(pip, 0) * FINGER_RATIO
    thumb = d(4, 17) > d(3, 17) * 1.05 and d(4, 5) > size * 0.55
    n = sum(up.values())
    if d(4, 8) < size * 0.45 and up["middle"] and up["ring"] and up["pinky"]:
        return "ok", size
    if n == 0:
        if thumb:
            rise = (
                p[2][1] - p[4][1]
            )  # thumb tip above its base (image y grows downward)
            if rise > size * 0.4 and rise > abs(p[4][0] - p[2][0]) * 0.8:
                return "thumbs_up", size
            return None, size  # thumb out sideways: unclear
        return "fist", size
    return str(n + (1 if thumb else 0)), size


# ---------------------------------- face tracks ----------------------------------


class Track:
    _ids = 0

    def __init__(self, box, row, score, now, recog):
        Track._ids += 1
        self.id = Track._ids
        self.box, self.row, self.score = box, row, score
        self.first_seen = self.last_seen = now
        self.votes = deque(maxlen=5)
        self.recog = recog
        self.name = None if recog else "?"  # None = not decided yet, "?" = stranger
        self.emb, self.emb_t = None, 0.0

    def update(self, box, row, score, now):
        self.box, self.row, self.score, self.last_seen = box, row, score, now

    def width(self):
        return self.box[2] - self.box[0]

    def area(self):
        return max(0, self.box[2] - self.box[0]) * max(0, self.box[3] - self.box[1])

    def add_vote(self, v):
        self.votes.append(v)
        top, n = Counter(self.votes).most_common(1)[0]
        if n >= 2:
            self.name = top

    def reset_id(self):
        self.votes.clear()
        self.name = None if self.recog else "?"


# ------------------------------------ actions ------------------------------------


def run_action(buddy, fn, *args):
    """Same locking as Buddy.do(): one action at a time, mic muted while it runs."""
    if not buddy.lock.acquire(blocking=False):
        return False
    buddy.busy.set()
    try:
        fn(*args)
    except Exception:
        log.exception("Action failed")
    finally:
        buddy.mute_until = time.monotonic() + 0.8
        buddy.busy.clear()
        buddy.reset_needed.set()
        buddy.lock.release()
    return True


def P(over=None):
    """REST_POSE with some servos changed."""
    p = dict(jb.REST_POSE)
    p.update(over or {})
    return p


# ------------------------------------- show -------------------------------------


class Show:
    def __init__(
        self,
        buddy,
        arm,
        voice,
        engine,
        db,
        hands,
        camera,
        camera_wait,
        display,
        pan_sign,
        tilt_sign,
        stop,
        greet=True,
        quiet=False,
    ):
        self.buddy, self.arm, self.voice = buddy, arm, voice
        self.engine, self.db, self.hands = engine, db, hands
        self.camera, self.camera_wait, self.display = camera, camera_wait, display
        self.stop, self.greet_on, self.quiet = stop, greet, quiet
        live = bool(arm) and not getattr(arm, "dry_run", False)
        self.home_pan = float(jb.REST_POSE[1])
        self.pan, self.lift = self.home_pan, 0.0
        self.pan_sign = (
            1 if pan_sign in ("auto", None) else (1 if int(pan_sign) > 0 else -1)
        )
        self.tilt_sign = (
            1 if tilt_sign in ("auto", None) else (1 if int(tilt_sign) > 0 else -1)
        )
        self.need_pan_cal = pan_sign in ("auto", None) and live
        self.need_tilt_cal = tilt_sign in ("auto", None) and live
        self.pan_ok = self.tilt_ok = True
        self.mode = "idle"  # idle | face | hand
        self.cmds = queue.Queue()
        self.tracks = []
        self.latest, self.latest_lock = None, threading.Lock()
        self.greeted, self.last_unknown = {}, 0.0
        self.need_name, self.pending, self.enrolling = threading.Event(), None, False
        self.g_hist = deque(maxlen=10)
        self.g_last_name, self.g_stable_t, self.g_trigger_t = None, 0.0, 0.0
        self.last_one_finger = 0.0
        self.g_cur, self.g_cur_since = None, 0.0
        self.suppress_until, self.last_hand_t = 0.0, 0.0
        self.abort = threading.Event()  # set = skip the rest of a running gesture trick
        self.fist_since = 0.0
        self.lock_id, self.lock_emb = None, None
        self.target_seen, self.homed, self.hxy = 0.0, False, None
        self._last_cmd_pose = 0.0
        self._thread = None

    # ---------- small helpers ----------
    def _say(self, text):
        if self.voice:
            self.voice.say(text)
        else:
            log.info("[quiet] SAY: %s", text)

    def _announce(self, text):
        if self.quiet or not self.voice:
            log.info("[quiet] ANNOUNCE: %s", text)
            return

        def go():
            for _ in range(
                40
            ):  # wait up to 4 s for a running reaction to finish talking
                if self.stop.is_set():
                    return
                if not self.buddy.lock.locked():
                    self.buddy.announce(text)
                    return
                time.sleep(0.1)

        threading.Thread(target=go, daemon=True).start()

    def _kick(self, fn, *args):
        threading.Thread(
            target=run_action, args=(self.buddy, fn) + args, daemon=True
        ).start()

    def _send(self, pose, dur):
        if not self.arm:
            log.debug("[no arm] send %s", pose)
            return
        try:
            self.arm.send(pose, dur)
        except Exception:
            log.exception("Could not send to the arm")

    def _move(self, pose, dur):
        if self.abort.is_set():  # a follow command arrived: drop the trick at once
            return
        if self.arm:
            self.arm.move(pose, dur)
        else:
            time.sleep(dur)

    @staticmethod
    def lift_pose(t):
        """Servos 2/3/4 around REST_POSE: t=0 is REST_POSE, +1 up, -1 down (see LIFT_DELTA)."""
        return {s: int(round(jb.REST_POSE[s] + t * LIFT_DELTA[s])) for s in (2, 3, 4)}

    def hand_pose(self):
        return {
            1: int(self.pan),
            **self.lift_pose(self.lift),
            5: jb.REST_POSE[5],
            10: jb.REST_POSE[10],
        }

    def go_home(self):
        self._move(jb.REST_POSE, 1.5)
        self.pan, self.lift = self.home_pan, 0.0

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def join(self, timeout=4.0):
        if self._thread:
            self._thread.join(timeout)

    # ---------- fun arm moves (small swings around REST_POSE) ----------
    def mv_shake(self):
        for _ in range(3):
            self._move(P({1: 420}), 0.3)
            self._move(P({1: 580}), 0.3)
        self._move(P(), 0.4)

    def mv_nod(self):
        for _ in range(3):
            self._move(P({4: 330}), 0.3)
            self._move(P({4: 470}), 0.3)
        self._move(P(), 0.4)

    def mv_twist(self):
        for _ in range(2):
            self._move(P({5: 350}), 0.35)
            self._move(P({5: 650}), 0.35)
        self._move(P(), 0.4)

    def mv_clap(self):
        for _ in range(4):
            self._move(P({10: 300}), 0.25)
            self._move(P({10: 600}), 0.25)

    def mv_clap_nod(self):
        self.mv_clap()
        self.mv_nod()

    def mv_dance(self):
        a = {1: 430, 4: 340, 5: 380, 10: 300}
        b = {1: 570, 4: 470, 5: 620, 10: 600}
        for _ in range(5):
            self._move(P(a), 0.4)
            self._move(P(b), 0.4)
        self._move(P(), 0.5)

    # --- gesture moves: each is small, about 2 seconds, in a DIFFERENT direction, ends at REST ---
    def mv_updown(self):  # gesture 1: up / down (servos 3+4 together)
        up, down = P(self.lift_pose(0.4)), P(self.lift_pose(-0.4))
        for pose in (up, down, up, P()):
            self._move(pose, 0.5)

    def mv_leftright(self):  # gesture 2: left / right (servo 1)
        for pose in (P({1: 440}), P({1: 560}), P({1: 440}), P({1: 560}), P()):
            self._move(pose, 0.4)

    def mv_wrist(self):  # gesture 3: wrist twist (servo 5)
        for pose in (P({5: 380}), P({5: 620}), P({5: 380}), P({5: 620}), P()):
            self._move(pose, 0.4)

    def mv_sway(self):  # gesture 5: diagonal sway (servos 1+4+5 together)
        a = P({1: 450, 4: 350, 5: 430})
        b = P({1: 550, 4: 450, 5: 570})
        for pose in (a, b, a, P()):
            self._move(pose, 0.5)

    def mv_lean(self):  # fist: lean back and return (servos 3+4 down)
        self._move(P(self.lift_pose(-0.6)), 0.7)
        self._move(P(self.lift_pose(-0.6)), 0.6)
        self._move(P(), 0.7)

    def mv_yes(self):  # thumbs up: double nod (servo 4)
        for pose in (P({4: 350}), P({4: 450}), P({4: 350}), P({4: 450}), P()):
            self._move(pose, 0.4)

    def mv_wiggle(self):  # OK sign: wiggle (servos 1+5 against each other)
        for pose in (
            P({1: 460, 5: 400}),
            P({1: 540, 5: 600}),
            P({1: 460, 5: 400}),
            P({1: 540, 5: 600}),
            P(),
        ):
            self._move(pose, 0.4)

    def mv_wave(self):
        if self.arm:
            self.arm.wave()
        else:
            time.sleep(4)

    def _speak_and_move(self, text, move):
        if self.quiet:
            self._say(text)
            return
        t = threading.Thread(target=self._say, args=(text,))
        t.start()
        self.buddy.moving.set()  # the follower pauses while the arm does a trick
        try:
            getattr(self, "mv_" + move)()
        finally:
            self.buddy.moving.clear()
        t.join()

    def _greet_known(self, name):
        self._speak_and_move(random.choice(GREET_KNOWN).format(name=name), "wave")

    def _greet_unknown(self):
        self._speak_and_move(random.choice(GREET_UNKNOWN), "wave")

    def _react(self, g):
        lines, move = REACTIONS[g]
        self._speak_and_move(random.choice(lines), move)

    # ---------- people ----------
    def visible_name(self):
        now = time.monotonic()
        seen = [
            t
            for t in self.tracks
            if now - t.last_seen < 0.6 and t.name not in (None, "?")
        ]
        return max(seen, key=lambda t: t.area()).name if seen else None

    def print_people(self):
        if not self.db.people:
            print("No people saved yet.")
        for n in sorted(self.db.people):
            print(f"  {n}  ({self.db.photos(n)} photos)")

    def delete_person(self, name):
        name = clean_name(name)
        if name in self.db.people:
            self.db.remove(name)
            for t in self.tracks:
                t.reset_id()
            print(f"Deleted {name}")
        elif name:
            print(f"No such person: {name}")

    def request_enroll(self):
        if self.enrolling or self.need_name.is_set():
            return
        self.cmds.put("stop")
        self._kick(self._capture_photos)

    def _capture_photos(self):
        if not self.engine.can_recognize:
            self._say("Sorry, my face memory is not installed.")
            return
        self.enrolling = True
        try:
            self._say(
                "Let us save your face. Please stand close and look at the camera. "
                "I will take six photos."
            )
            prompts = [
                "Good.",
                "Turn a little to your left.",
                "Now a little to your right.",
                "Smile!",
                "Lift your chin a little.",
                "",
            ]
            images, embs = [], []
            deadline = time.monotonic() + 50
            last, last_seq, warned = 0.0, -1, False
            while (
                len(images) < ENROLL_PHOTOS
                and time.monotonic() < deadline
                and not self.stop.is_set()
            ):
                time.sleep(0.05)
                with self.latest_lock:
                    snap = self.latest
                if (
                    snap is None
                    or snap["seq"] == last_seq
                    or time.monotonic() - last < ENROLL_GAP
                ):
                    continue
                last_seq = snap["seq"]
                faces = sorted(
                    snap["faces"],
                    key=lambda f: -(f[0][2] - f[0][0]) * (f[0][3] - f[0][1]),
                )
                if not faces:
                    continue
                box, row, score = faces[0]
                area = (box[2] - box[0]) * (box[3] - box[1])
                if (
                    len(faces) > 1
                    and (faces[1][0][2] - faces[1][0][0])
                    * (faces[1][0][3] - faces[1][0][1])
                    > 0.4 * area
                ):
                    if not warned:
                        warned = True
                        self._say("One person at a time please.")
                    continue
                if box[2] - box[0] < ENROLL_MIN_FACE or score < FACE_MIN_SCORE:
                    continue
                frame = snap["frame"]
                H, W = frame.shape[:2]
                mx, my = int((box[2] - box[0]) * 0.3), int((box[3] - box[1]) * 0.3)
                crop = frame[
                    max(0, box[1] - my) : min(H, box[3] + my),
                    max(0, box[0] - mx) : min(W, box[2] + mx),
                ]
                if (
                    crop.size == 0
                    or cv2.Laplacian(
                        cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F
                    ).var()
                    < 20
                ):
                    continue  # too blurry
                emb = self.engine.embed(frame, row)
                if emb is None:
                    continue
                images.append(crop.copy())
                embs.append(emb)
                log.info("Registration photo %d/%d", len(images), ENROLL_PHOTOS)
                if prompts[len(images) - 1]:
                    self._say(prompts[len(images) - 1])
                last = time.monotonic()
            if len(images) < ENROLL_MIN_PHOTOS:
                self._say(
                    "Sorry, I could not see your face clearly. Please come closer and try again."
                )
                return
            self.pending = (images, embs)
            self.need_name.set()
            self._say("Thank you! Now please type your name on the keyboard.")
        finally:
            self.enrolling = False

    def finish_enroll(self, name):
        pend, self.pending = self.pending, None
        self.need_name.clear()
        name = clean_name(name)
        if not pend:
            return
        if not name:
            print("Cancelled - nothing saved.")
            self._announce("Okay, I did not save you.")
            return
        self.db.add(name, pend[0], pend[1])
        for t in self.tracks:
            t.reset_id()
        self.greeted[name] = time.monotonic()
        print(
            f"Saved {name} ({self.db.photos(name)} photos). Known: {', '.join(sorted(self.db.people))}"
        )
        self._announce(f"Nice to meet you, {name}! I will remember you.")

    # ---------- keys ----------
    def on_key(self, ch):
        if ch == "r":
            self.request_enroll()
        elif ch == "l":
            self.print_people()
        elif ch == "f":
            self.cmds.put("stop" if self.mode == "face" else "face")
        elif ch == "k":
            self.interrupt()
            self.cmds.put("stop" if self.mode == "hand" else "hand")
        elif ch == "s":
            self.cmds.put("stop")
        elif ch == "p":
            self.pan_sign, self.pan_ok = -self.pan_sign, True
            print(f"pan sign is now {self.pan_sign}")
        elif ch == "v":
            self.tilt_sign, self.tilt_ok = -self.tilt_sign, True
            print(f"tilt sign is now {self.tilt_sign}")
        elif ch == "q":
            self.stop.set()
        elif ch == "?":
            print(HELP)
        elif ch in jb.KEYMAP and not self.quiet:
            threading.Thread(
                target=self.buddy.do, args=(jb.KEYMAP[ch],), daemon=True
            ).start()

    # ---------- main vision loop ----------
    def run(self):
        try:
            self._run()
        except Exception:
            log.exception("Vision loop crashed")
            self.stop.set()

    def _run(self):
        try:
            cam = pf.open_camera(self.camera, self.camera_wait)
        except Exception as e:
            log.error("%s", e)
            self.stop.set()
            return
        log.info("Camera ready")
        seq, last_t, was_paused = 0, time.monotonic(), False
        fps, frames, fps_t = 0.0, 0, time.monotonic()
        try:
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
                frames += 1
                if now - fps_t >= 2.0:
                    fps, frames, fps_t = frames / (now - fps_t), 0, now

                if self.buddy.moving.is_set():  # a wave / trick owns the arm
                    was_paused = True
                    continue
                if was_paused:
                    was_paused = False
                    self.pan, self.lift, self.hxy = self.home_pan, 0.0, None
                    if self.mode == "hand":
                        self.lift = HAND_START_LIFT
                        self._move(self.hand_pose(), 1.0)

                if self.mode != "hand":  # hand mode skips faces to save CPU
                    self._update_tracks(self.engine.detect(frame), now)
                    self._identify(frame, now)
                else:
                    self.tracks = []
                with self.latest_lock:
                    self.latest = {
                        "frame": frame,
                        "seq": seq,
                        "faces": [
                            (t.box, t.row, t.score)
                            for t in self.tracks
                            if t.last_seen == now
                        ],
                    }

                pts, label = None, None
                if self.hands and not self.enrolling:
                    pts = self.hands.process(frame)
                    if pts is not None:
                        self.last_hand_t = now
                        label, _ = classify_hand(pts)
                self._gestures(label, now)

                while True:
                    try:
                        c = self.cmds.get_nowait()
                    except queue.Empty:
                        break
                    seq = self._do_cmd(c, cam, seq, frame, pts, now)

                if self.mode == "face":
                    self._step_face(W, H, now, dt, label)
                elif self.mode == "hand":
                    self._step_hand(W, H, now, dt, pts, label)
                else:
                    self._auto_greet(now)

                if self.display and not self._draw(frame, pts, label, now, fps):
                    self.stop.set()
        finally:
            cam.close()
            if self.display:
                cv2.destroyAllWindows()

    # ---------- faces ----------
    def _update_tracks(self, rows, now):
        dets = []
        for r in rows:
            x, y, w, h = (float(v) for v in r[:4])
            dets.append(((int(x), int(y), int(x + w), int(y + h)), r, float(r[14])))
        used = set()
        for t in self.tracks:
            best, bi = None, 0.3
            for i, (box, _r, _s) in enumerate(dets):
                if i in used:
                    continue
                o = pf.iou(box, t.box)
                if o > bi:
                    best, bi = i, o
            if best is not None:
                used.add(best)
                t.update(*dets[best], now)
        for i, (box, r, s) in enumerate(dets):
            if i not in used:
                self.tracks.append(Track(box, r, s, now, self.engine.can_recognize))
        self.tracks = [t for t in self.tracks if now - t.last_seen < 1.0]

    def _identify(self, frame, now):
        """Fingerprint at most one face per frame (it is the slow part)."""
        if not self.engine.can_recognize:
            return
        todo = []
        for t in self.tracks:
            if t.last_seen != now or t.width() < MIN_ID_FACE:
                continue
            if self.mode == "face" and t.id == self.lock_id:
                interval = 1.0
            else:
                interval = 4.0 if t.name is not None else 0.4
            if t.emb is None or now - t.emb_t > interval:
                todo.append(t)
        if not todo:
            return
        t = max(todo, key=lambda x: x.area())
        emb = self.engine.embed(frame, t.row)
        if emb is None:
            return
        t.emb, t.emb_t = emb, now
        name, sim = self.db.identify(emb)
        t.add_vote(name or "?")
        log.debug("track %d -> %s (%.2f)", t.id, name, sim)

    def _auto_greet(self, now):
        if (
            not self.greet_on
            or self.enrolling
            or self.need_name.is_set()
            or self.buddy.lock.locked()
        ):
            return
        big = [
            t
            for t in self.tracks
            if t.last_seen == now and t.width() >= MIN_GREET_FACE and t.name is not None
        ]
        for t in sorted(big, key=lambda x: -x.area()):
            if t.name != "?":
                if now - self.greeted.get(t.name, -1e9) > GREET_COOLDOWN:
                    self.greeted[t.name] = now
                    log.info("Greeting %s", t.name)
                    self._kick(self._greet_known, t.name)
                    return
            elif (
                now - t.first_seen > UNKNOWN_SEEN_FOR
                and now - self.last_unknown > UNKNOWN_COOLDOWN
            ):
                self.last_unknown = now
                log.info("Greeting a stranger")
                self._kick(self._greet_unknown)
                return

    # ---------- gestures ----------
    def _gestures(self, label, now):
        self.g_hist.append(label)
        if label == "1":
            self.last_one_finger = now
        counts = Counter(x for x in self.g_hist if x)
        stable = None
        if counts:
            g, n = counts.most_common(1)[0]
            if n >= GESTURE_VOTES:
                stable = g
        if stable is None:
            self.g_cur = None
            if now - self.g_stable_t > 1.0:
                self.g_last_name = (
                    None  # hand gone or unclear: ready for the next gesture
                )
            return
        self.g_stable_t = now
        if stable != self.g_cur:
            self.g_cur, self.g_cur_since = stable, now
        if stable == self.g_last_name or self.mode != "idle":
            return
        if now < self.suppress_until or now - self.g_cur_since < GESTURE_HOLD.get(
            stable, 0.0
        ):
            return
        if (
            now - self.g_trigger_t < GESTURE_GAP
            or self.buddy.lock.locked()
            or self.enrolling
        ):
            return
        self.g_last_name, self.g_trigger_t = stable, now
        log.info("GESTURE: %s", stable)
        if self.quiet:
            return
        self._kick(self._react, stable)

    # ---------- commands ----------
    def _set_mode(self, m, now):
        old = self.mode
        if m == "hand":
            self.pan, self.lift, self.hxy = self.home_pan, HAND_START_LIFT, None
            self._move(self.hand_pose(), 1.0)
        elif m == "face":
            self.pan = self.home_pan
        elif old != "idle":
            self.go_home()
        self.mode = m
        self.target_seen, self.homed, self.fist_since = time.monotonic(), False, 0.0
        log.info("Mode: %s", m)

    def _do_cmd(self, c, cam, seq, frame, pts, now):
        if self.abort.is_set():  # a gesture trick was cut short: back to REST first
            self.abort.clear()
            self._move(jb.REST_POSE, 0.8)
        if c == "stop":
            if self.mode != "idle":
                self._set_mode("idle", now)
                self._announce("Okay, I will stop following.")
        elif c == "face":
            fresh = [t for t in self.tracks if t.last_seen == now]
            if not fresh:
                self._announce("I cannot see anyone. Please stand in front of me.")
                return seq
            t = max(fresh, key=lambda x: x.area())
            if t.emb is None and self.engine.can_recognize:
                t.emb, t.emb_t = self.engine.embed(frame, t.row), now
            seq = self._ensure_cal(cam, seq, tilt=TILT_FOR_FACE)
            self.lock_id, self.lock_emb = t.id, t.emb
            self._set_mode("face", now)
            who = f"{t.name}, " if t.name not in (None, "?") else ""
            self._announce(f"Okay {who}I will follow you.".replace("Okay I", "Okay, I"))
        elif c == "hand":
            if not self.hands:
                self._announce("My hand tracking is not installed.")
            elif now - self.last_hand_t > 1.5:
                self._announce("Show me your hand first, with one finger up.")
            else:
                seq = self._ensure_cal(cam, seq, tilt=True)
                self._set_mode("hand", now)
                self._announce("Okay, following your finger.")
        return seq

    def interrupt(self):
        """A follow command arrived: no reactions for 5 s, and cut a running trick short."""
        self.suppress_until = time.monotonic() + 5.0
        if self.buddy.lock.locked():
            self.abort.set()

    def voice_follow(self):
        self.interrupt()
        self.cmds.put(
            "hand" if time.monotonic() - self.last_one_finger < 2.0 else "face"
        )

    def _stop_by_fist(self, now):
        self.g_last_name, self.g_trigger_t = "fist", now
        self._set_mode("idle", now)
        self._announce("Okay, I stopped following.")

    # ---------- following ----------
    def _steer(self, ex, ey, dt, tilt):
        hand = self.mode == "hand"
        pan_kp = HAND_PAN_KP if hand else pf.PAN_KP
        pan_max = HAND_PAN_SPEED if hand else pf.PAN_MAX_SPEED
        dead = HAND_DEADBAND if hand else pf.PAN_DEADBAND
        dur = HAND_SEND_DURATION if hand else SEND_DURATION
        changed = False
        if self.pan_ok and abs(ex) > dead:  # left / right -> servo 1
            sp = clamp(self.pan_sign * pan_kp * ex, -pan_max, pan_max)
            new = clamp(self.pan + sp * dt, pf.PAN_MIN, pf.PAN_MAX)
            changed |= int(new) != int(self.pan)
            self.pan = new
        if (
            tilt and self.tilt_ok and abs(ey) > dead
        ):  # up / down -> servos 3 + 4 together
            sp = clamp(self.tilt_sign * LIFT_KP * ey, -LIFT_MAX_SPEED, LIFT_MAX_SPEED)
            new = clamp(self.lift + sp * dt, LIFT_MIN, LIFT_MAX)
            changed |= abs(new - self.lift) > 1e-3
            self.lift = new
        if changed:
            pose = {1: int(round(self.pan))}
            if tilt:
                pose.update(
                    self.lift_pose(self.lift)
                )  # servos 1,2,3,4 in ONE message = in sync
            self._send(pose, dur)

    def _lost(self, now, giveup, text):
        lost = now - self.target_seen
        if lost > pf.LOST_HOME and not self.homed:
            self.homed = True
            self.go_home()
            if self.mode == "hand":
                self.lift = HAND_START_LIFT
                self._move(self.hand_pose(), 1.0)
        if lost > giveup:
            self._set_mode("idle", now)
            self._announce(text)

    def _fist_check(self, label, now):
        if label == "fist":
            if not self.fist_since:
                self.fist_since = now
            elif now - self.fist_since > FIST_STOP_SECONDS:
                self._stop_by_fist(now)
                return True
        else:
            self.fist_since = 0.0
        return False

    def _step_face(self, W, H, now, dt, label):
        if self._fist_check(label, now):
            return
        tr = None
        if self.lock_id is not None:
            tr = next(
                (t for t in self.tracks if t.id == self.lock_id and t.last_seen == now),
                None,
            )
            if (
                tr is not None
                and tr.emb is not None
                and self.lock_emb is not None
                and now - tr.emb_t < 1.0
                and float(tr.emb @ self.lock_emb) < LOCK_SWAP
            ):
                tr = None  # tracker swapped to someone else
        if tr is None:
            fresh = [t for t in self.tracks if t.last_seen == now]
            if self.lock_emb is not None:
                best, bs = None, LOCK_MATCH
                for t in fresh:
                    if t.emb is not None:
                        s = float(t.emb @ self.lock_emb)
                        if s > bs:
                            best, bs = t, s
                tr = best
            elif fresh:
                tr = max(fresh, key=lambda x: x.area())
            if tr is not None:
                self.lock_id = tr.id
        if tr is not None:
            self.target_seen, self.homed = now, False
            ex = ((tr.box[0] + tr.box[2]) / 2.0 - W / 2.0) / (W / 2.0)
            ey = ((tr.box[1] + tr.box[3]) / 2.0 - H / 2.0) / (H / 2.0)
            self._steer(ex, ey, dt, TILT_FOR_FACE)
        else:
            self._lost(now, FACE_GIVEUP, "I lost you. Come back and say follow me.")

    def _step_hand(self, W, H, now, dt, pts, label):
        if self._fist_check(label, now):
            return
        if pts is None or label is None and pts is None:
            self.hxy = None
            self._lost(now, HAND_GIVEUP, "I lost your hand.")
            return
        self.target_seen, self.homed = now, False
        tip = pts[8]  # always the index fingertip
        if self.hxy is None:
            self.hxy = (float(tip[0]), float(tip[1]))
        else:
            a = HAND_SMOOTH
            self.hxy = (
                a * float(tip[0]) + (1 - a) * self.hxy[0],
                a * float(tip[1]) + (1 - a) * self.hxy[1],
            )
        ex = (self.hxy[0] - W / 2.0) / (W / 2.0)
        ey = (self.hxy[1] - H / 2.0) / (H / 2.0)
        self._steer(ex, ey, dt, True)

    # ---------- direction calibration (done once, the first time you start following) ----------
    def _newest(self, cam, seq, timeout=2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout and not self.stop.is_set():
            f, s = cam.read(seq)
            if f is not None:
                return f, s
            time.sleep(0.02)
        return None, seq

    def _ensure_cal(self, cam, seq, tilt):
        if self.need_pan_cal:
            seq = self._calibrate(cam, seq, "pan")
            self.need_pan_cal = False
        if tilt and self.need_tilt_cal:
            seq = self._calibrate(cam, seq, "tilt")
            self.need_tilt_cal = False
        return seq

    def _calibrate(self, cam, seq, axis):
        home = int(self.home_pan)
        if axis == "pan":
            a, b = {1: home}, {1: home + pf.PAN_CAL_STEP}
        else:
            a, b = {1: home, **self.lift_pose(0.0)}, {
                1: home,
                **self.lift_pose(LIFT_CAL_STEP),
            }
        self.buddy.moving.set()
        ok = False
        try:
            log.info(
                "Checking the %s direction: the arm moves a little - keep the view still...",
                axis,
            )
            f0, seq = self._newest(cam, seq)
            self._send(b, 0.7)
            time.sleep(1.5)
            f1, seq = self._newest(cam, seq)
            self._send(a, 0.7)
            time.sleep(1.3)
            if f0 is not None and f1 is not None:

                def prep(f):
                    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                    return cv2.resize(
                        g, (320, int(g.shape[0] * 320 / g.shape[1]))
                    ).astype(np.float32)

                g0, g1 = prep(f0), prep(f1)
                win = cv2.createHanningWindow((g0.shape[1], g0.shape[0]), cv2.CV_32F)
                (dx, dy), resp = cv2.phaseCorrelate(g0, g1, win)
                shift = dx if axis == "pan" else dy
                log.info("Picture moved %.1f px (confidence %.2f)", shift, resp)
                if abs(shift) >= pf.PAN_CAL_MIN_SHIFT and resp >= 0.05:
                    sign = 1 if shift < 0 else -1
                    if axis == "pan":
                        self.pan_sign = sign
                    else:
                        self.tilt_sign = sign
                    ok = True
                    log.info(
                        "%s direction measured: %d  (next time you can pass --%s-sign %d)",
                        axis,
                        sign,
                        axis,
                        sign,
                    )
        finally:
            self.buddy.moving.clear()
        if not ok:
            if axis == "pan":
                self.pan_ok = False
            else:
                self.tilt_ok = False
            log.error(
                "Could not measure the %s direction (scene too plain, or camera not on the arm). "
                "%s steering is OFF. Point at a textured scene, or use --%s-sign 1 / -1.",
                axis,
                axis,
                axis,
            )
            self._announce("I could not work out which way to turn.")
        return seq

    # ---------- overlay ----------
    def _draw(self, frame, pts, label, now, fps):
        vis = frame.copy()
        for t in self.tracks:
            if t.last_seen != now:
                continue
            x1, y1, x2, y2 = t.box
            known = t.name not in (None, "?")
            col = (
                (0, 255, 0)
                if (self.mode == "face" and t.id == self.lock_id)
                else ((255, 200, 0) if known else (0, 200, 255))
            )
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            txt = t.name if known else ("stranger" if t.name == "?" else "...")
            cv2.putText(vis, txt, (x1, max(16, y1 - 6)), FONT, 0.65, col, 2)
        if pts is not None and self.hands:
            self.hands.draw(vis, pts)
        if self.mode == "hand":  # crosshair = where the arm is aiming
            cv2.drawMarker(
                vis,
                (vis.shape[1] // 2, vis.shape[0] // 2),
                (0, 255, 255),
                cv2.MARKER_CROSS,
                28,
                2,
            )
        dot = None
        if self.mode == "hand" and self.hxy is not None:
            dot = self.hxy
        elif (
            pts is not None and label == "1"
        ):  # preview: dot shows as soon as 1 finger is up
            dot = (float(pts[8][0]), float(pts[8][1]))
        if dot is not None:
            c = (int(dot[0]), int(dot[1]))
            cv2.circle(vis, c, 9, (0, 0, 255), -1)
            cv2.circle(vis, c, 14, (255, 255, 255), 2)
            if self.mode == "hand":
                cv2.line(
                    vis, (vis.shape[1] // 2, vis.shape[0] // 2), c, (0, 255, 255), 1
                )
        if label:
            cv2.putText(vis, f"hand: {label}", (8, 48), FONT, 0.8, (0, 255, 255), 2)
        cv2.putText(
            vis,
            f"{self.mode.upper()} pan={int(self.pan)} lift={self.lift:.2f} {fps:.0f}fps",
            (8, 22),
            FONT,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            "[r]egister [f]ace-follow [k]finger-follow [s]top [q]uit",
            (8, vis.shape[0] - 10),
            FONT,
            0.5,
            (255, 255, 255),
            1,
        )
        cv2.imshow("jetarm show", vis)
        k = cv2.waitKey(1) & 0xFF
        if k != 255 and k < 128:
            self.on_key(chr(k).lower())
        return not self.stop.is_set()


# ------------------------------------ keyboard ------------------------------------


def _key_loop_windows(show, stop):
    print(HELP)
    while not stop.is_set():
        if show.need_name.is_set():
            show.finish_enroll(
                input(
                    "\n>>> Type the person's name, then press Enter (empty = cancel): "
                )
            )
            continue
        if not msvcrt.kbhit():
            time.sleep(0.05)
            continue
        ch = msvcrt.getwch().lower()
        if ch == "d":
            show.print_people()
            show.delete_person(input("\n>>> Name to delete (empty = cancel): "))
        else:
            show.on_key(ch)


def key_loop(show, stop):
    if not sys.stdin.isatty():
        while not stop.is_set():
            if show.need_name.is_set():
                show.finish_enroll("Guest" + time.strftime("%H%M%S"))
            stop.wait(0.3)
        return
    if os.name == "nt":
        _key_loop_windows(show, stop)
    else:
        _key_loop_posix(show, stop)


def _key_loop_posix(show, stop):
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)

    def ask(prompt):
        termios.tcsetattr(fd, termios.TCSADRAIN, old)  # normal typing mode for the name
        try:
            return input(prompt)
        except EOFError:
            return ""
        finally:
            tty.setcbreak(fd)

    try:
        tty.setcbreak(fd)
        print(HELP)
        while not stop.is_set():
            if show.need_name.is_set():
                show.finish_enroll(
                    ask(
                        "\n>>> Type the person's name, then press Enter (empty = cancel): "
                    )
                )
                continue
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            ch = sys.stdin.read(1).lower()
            if ch == "d":
                show.print_people()
                show.delete_person(ask("\n>>> Name to delete (empty = cancel): "))
            else:
                show.on_key(ch)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# -------------------------------------- tests --------------------------------------


def check_models():
    print(f"OpenCV {cv2.__version__}")
    print("  YuNet support :", hasattr(cv2, "FaceDetectorYN_create"))
    print("  SFace support :", hasattr(cv2, "FaceRecognizerSF_create"))
    for p in (YUNET_FILE, SFACE_FILE):
        print(
            f"  {p.name}: {'OK' if p.exists() and p.stat().st_size > 50_000 else 'MISSING (run --download-models)'}"
        )
    try:
        FaceEngine()
        print("FACE ENGINE : OK (names will work)")
    except Exception as e:
        print("FACE ENGINE : FAIL ->", e)
    try:
        h = HandTracker()
        blank = np.zeros((480, 640, 3), np.uint8)
        h.process(blank)
        print("HAND TRACKER: OK")
    except Exception as e:
        print(
            "HAND TRACKER: FAIL ->",
            e,
            "\n  (fix: pip3 install mediapipe, or run with --no-hands)",
        )
    for mod, why in (
        ("rclpy", "ROS2"),
        ("vosk", "voice input"),
        ("sounddevice", "mic/speaker"),
    ):
        try:
            __import__(mod)
            print(f"{why:12}: OK")
        except Exception as e:
            print(f"{why:12}: FAIL -> {e}")
    print("Model folder:", MODEL_DIR)


def extend_intents():
    new = [
        ("stop_follow", ["stop following", "stop"]),
        ("register", ["register me"]),
        (
            "hand_follow",
            ["follow my hand", "follow my finger", "follow hand", "follow finger"],
        ),
        ("who_am_i", ["who am i"]),
    ]
    jb.INTENTS[:0] = new  # in place: jb.match_intent sees it
    jb.GRAMMAR[:] = list(
        dict.fromkeys([p for _, ph in jb.INTENTS for p in ph] + ["[unk]"])
    )


# ------------------------------------- main -------------------------------------


def main():
    ap = argparse.ArgumentParser(
        description="JetArm roadshow: faces, names, gestures, following"
    )
    ap.add_argument(
        "--download-models",
        action="store_true",
        help="download the face models and exit",
    )
    ap.add_argument(
        "--test",
        choices=["models", "vision"],
        help="models = check libraries/models; vision = camera+faces+hands only (no arm, no voice)",
    )
    ap.add_argument(
        "--live", action="store_true", help="really move the arm (default: dry run)"
    )
    ap.add_argument(
        "--no-arm",
        action="store_true",
        help="never create or move the arm; camera and voice still run",
    )
    ap.add_argument("--backend", choices=["cli", "rclpy"], default="rclpy")
    ap.add_argument("--tts", choices=["kokoro", "espeak"], default=jb.TTS_ENGINE)
    ap.add_argument(
        "--camera",
        default="0" if os.name == "nt" else "ros:/depth_cam/rgb/image_raw",
        help="0 = first USB webcam on Windows; ros:/topic on the JetArm",
    )
    ap.add_argument(
        "--launch-camera",
        action="store_true",
        help="start/stop the camera driver for you",
    )
    ap.add_argument(
        "--show",
        action="store_true",
        help="show the camera window on the robot's screen",
    )
    ap.add_argument("--pan-sign", default="auto", choices=["auto", "1", "-1"])
    ap.add_argument("--tilt-sign", default="auto", choices=["auto", "1", "-1"])
    ap.add_argument(
        "--no-hands",
        action="store_true",
        help="skip MediaPipe (no gestures / finger follow)",
    )
    ap.add_argument(
        "--no-greet", action="store_true", help="do not greet people automatically"
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.download_models:
        download_models()
        return
    if args.test == "models":
        check_models()
        return

    quiet = args.test == "vision"
    dry_run = not args.live
    if args.show and "DISPLAY" not in os.environ:
        os.environ["DISPLAY"] = ":0"
    log.info(
        "Mode: %s",
        (
            "TEST VISION (no arm, no voice)"
            if quiet
            else (
                "NO ARM (camera and voice only)"
                if args.no_arm
                else (
                    "DRY RUN (arm will not move)" if dry_run else "LIVE (arm WILL move)"
                )
            )
        ),
    )

    engine = make_engine()
    db = FaceDB(FACES_DIR)
    hands = None
    if not args.no_hands:
        try:
            hands = HandTracker()
            log.info("Hand tracking: MediaPipe ON")
        except Exception as e:
            log.warning(
                "Hand gestures OFF (%s). Install with: pip3 install mediapipe", e
            )

    stop = threading.Event()
    driver = None
    if args.launch_camera:
        try:
            driver = pf.CameraDriver()
        except RuntimeError as e:
            log.error("%s", e)
            return

    arm = voice = None
    if quiet:
        buddy = jb.Buddy(None, None, None)
    else:
        if not args.no_arm:
            try:
                arm = jb.Arm(dry_run, args.backend)
            except ImportError as e:
                if not dry_run:
                    raise
                log.warning("ROS2 not available (%s) - running without an arm", e)
        voice = jb.Voice(args.tts)
        buddy = jb.Buddy(arm, voice, jb.JokeBook(jb.JOKES_FILE))

    show = Show(
        buddy,
        arm,
        voice,
        engine,
        db,
        hands,
        args.camera,
        pf.DRIVER_START_WAIT if driver else 8.0,
        args.show,
        args.pan_sign,
        args.tilt_sign,
        stop,
        greet=not args.no_greet,
        quiet=quiet,
    )

    def on_intent(intent):
        if intent in ("register", "remember"):
            show.request_enroll()
        elif intent == "follow":
            show.voice_follow()
        elif intent == "hand_follow":
            show.interrupt()
            show.cmds.put("hand")
        elif intent == "stop_follow":
            show.cmds.put("stop")
        elif intent == "who_am_i":
            n = show.visible_name()
            show._announce(
                f"You are {n}!"
                if n
                else "I do not know you yet. Ask my operator to register you."
            )
        elif intent in GREETWORD and show.visible_name():
            n = show.visible_name()
            show._kick(
                show._speak_and_move,
                f"{GREETWORD[intent]}, {n}! Welcome back. Great to see you.",
                "wave",
            )
        else:
            buddy.do(intent)

    try:
        if not quiet:
            extend_intents()
            if arm:
                arm.go_rest()
            voice.say(READY_LINE)
        show.start()
        if not quiet:
            if jb.KOKORO_PRECACHE:
                voice.prewarm(jb.fixed_phrases() + [READY_LINE] + GREET_UNKNOWN)
            threading.Thread(
                target=jb.run_listener,
                args=(on_intent, buddy.mic_blocked, buddy.reset_needed, stop),
                daemon=True,
            ).start()
        key_loop(show, stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        show.join()
        try:
            if not quiet:
                jb.power_down(arm, voice)
        finally:
            if arm:
                arm.close()
            if driver:
                driver.stop()


if __name__ == "__main__":
    main()
