#!/usr/bin/env python3
"""
JetArm Buddy - GREETER edition: wake word, greetings, wrong-greeting correction.

Hardware: Hiwonder JetArm (ROS2 image) on Jetson Orin Nano, USB mic + speaker.

WHAT IS SWITCHED ON
    hey jet arm ........ wakes the robot. It starts ASLEEP. (keyboard backup: u)
    jet arm sleep ...... waves goodbye, sinks to its off pose and sleeps. (keyboard backup: s)
        While asleep ONLY the wake word works. After waking, everything below works.
    hi jet arm ......... arm sweeps left to right, up to 10 photos, greets people by name (the others: guys)
    hi / hello / hey ... waves and welcomes you to Carpe Diem 2026
    good morning / good afternoon / good evening / good night
                         waves and greets. Say the WRONG greeting for the time of day (for example
                         "good morning" at 3 pm) and it shakes its head, corrects you, then greets
                         you properly.
    what can you do .... a funny answer or a fact, different every time
    are you a robot .... shakes "no", then nods "yes, I am a robot"
  The greetings carry Carpe Diem 2026 messages in small chunks - a different chunk each time.
    tambola (housie) ... say: welcome / start tombola / next number / previous number / repeat number /
                         pause / resume / clap / we have a winner / stop tombola (keys 1-9, 0, -).
                         Uses the greeter's own voice, mic, speaker and arm. Add --screen to serve the
                         big-screen page jet_arm_tambola_1.html on port 8000.

WHAT IS SWITCHED OFF (kept in this file as comments that start with "#| ")
    jokes, sound effects, time and date, singing, compliments, how are you, name, thanks, goodbye,
    who made you, how old are you, crowd noise meter, Simon Says.
  To switch one on again: search the file for "[OFF]", remove the leading "#| " from every line of
  that feature (config, answers, intents, methods, keys, tests) and add its phrase back to INTENTS.

One-time setup (do it while you have internet):
    sudo apt install espeak-ng libportaudio2
    pip3 install vosk sounddevice numpy
    pip3 install kokoro soundfile      # nicer voice; if missing, espeak-ng is used
    # Run '--test tts' ONCE while online: Kokoro downloads its model + voice to the
    # HuggingFace cache. After that you can run offline (export HF_HUB_OFFLINE=1).
    # unzip vosk-model-small-en-us-0.15 and set MODEL_PATH below

Test each part on its own (in this order):
    python3 jet_arm_buddy_greeter.py --test match    # 0. self-check of phrases, wake/sleep, answers (no hardware)
    python3 jet_arm_buddy_greeter.py --test tts      # 1. does the speaker talk?
    python3 jet_arm_buddy_greeter.py --test time     # 2. clock-aware greeting + a deliberately wrong greeting
    python3 jet_arm_buddy_greeter.py --test mic      # 3. does the mic hear the phrases (and the wake word)?
    python3 jet_arm_buddy_greeter.py --test wave     # 4. arm wave only (dry run unless --live)
    python3 jet_arm_buddy_greeter.py --test gesture  # 5. nod / shake no / wave
    python3 jet_arm_buddy_greeter.py --test intents  # 6. wake, every answer, sleep - one by one
    python3 jet_arm_buddy_greeter.py                 # 7. everything together (dry run)
    python3 jet_arm_buddy_greeter.py --live          # 8. everything, arm really moves

Pretend it is a different time of day (to test the wrong-greeting correction at your desk):
    python3 jet_arm_buddy_greeter.py --time 09:30    # morning   (05:00-11:59)
    python3 jet_arm_buddy_greeter.py --time 15:00    # afternoon (12:00-16:59)
    python3 jet_arm_buddy_greeter.py --time 18:30    # evening   (17:00-20:59)
    python3 jet_arm_buddy_greeter.py --time 23:00    # night     (21:00-04:59)

Choose the voice engine with --tts (default is TTS_ENGINE below):
    python3 jet_arm_buddy_greeter.py --test tts --tts espeak    # robotic espeak-ng voice only
    python3 jet_arm_buddy_greeter.py --live --tts espeak        # full run using espeak-ng

For the arm tests (wave, gesture, intents with --live, and the full run):
    sudo systemctl stop start_app_node.service      # stop the stock auto-start app
    ros2 launch sdk jetarm_sdk.launch.py             # terminal 1: hardware SDK
    python3 jet_arm_buddy_greeter.py ...             # terminal 2: this script

Keyboard (works in the terminal, no Enter needed) - your reliable backup when the room is noisy:
    u wake up (= "hey jet arm")      s sleep (= "jet arm sleep")
    h hello+wave   m good morning+wave   a afternoon   e evening   z good night
    g greet by the clock (it picks morning/afternoon/evening/night)
    w what can you do     r are you a robot (shake no, then nod yes)
    ? help              q quit
  (While asleep only u works.)

Spoken phrases (the mic only understands these, on purpose, so it stays reliable):
    hey jet arm / hey jet / wake up,  jet arm sleep / jet sleep / go to sleep,
    hi / hello / hey, good morning / afternoon / evening / night,
    what can you do, are you a robot

The clock is always India time (IST = UTC+5:30), whatever time zone Linux is set to.

List audio devices with:  python3 -m sounddevice
"""

import argparse
import importlib.util

# | import collections
import json
from typing import Optional
import logging
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Use only the local HuggingFace cache: no network calls when Kokoro loads.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# | import urllib.request
import queue
from datetime import datetime, timedelta, timezone
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:  # terminal key handling is POSIX-only
    import select
    import termios
    import tty

# ----------------------------- configuration -----------------------------

if os.name == "nt":
    MODEL_PATH = str(Path(__file__).resolve().parent / "vosk-model-small-en-us-0.15")
else:
    MODEL_PATH = "/home/ubuntu/aqu2kor/vosk-model-small-en-us-0.15"
MODEL_PATH = os.environ.get("JETARM_VOSK_MODEL", MODEL_PATH)
SAMPLE_RATE = 16000
mic_env = os.environ.get("JETARM_MIC_DEVICE", "")
# Mic index override: JETARM_MIC_DEVICE=N. Leave unset to auto-detect.
MIC_DEVICE = int(mic_env) if mic_env.isdigit() else None

# Servo bus topic (same as Hiwonder's bus_servo example)
SERVO_TOPIC = "/ros_robot_controller/bus_servo/set_position"

# Safety: the script starts in DRY RUN (only logs moves). Use --live to move the arm.
# Servo positions are 0-1000 (500 = centre, ~0.24 deg per unit). 10 = gripper.
# Tested poses for this arm:
REST_POSE = {1: 500, 2: 550, 3: 225, 4: 400, 5: 500, 10: 600}  # on script start
OFF_POSE = {1: 500, 2: 550, 3: 100, 4: 100, 5: 500, 10: 600}  # on script stop
RAISED_POSE = {1: 125, 2: 500, 3: 500, 4: 500, 5: 100, 10: 300}  # start of a wave
WAVE_LEFT = {1: 125, 2: 500, 3: 500, 4: 400, 5: 100, 10: 300}
WAVE_RIGHT = {1: 125, 2: 500, 3: 500, 4: 600, 5: 100, 10: 300}

WAVE_CYCLES = 4  # number of left-right swings
WAVE_HALF_PERIOD = 0.5  # seconds per half swing (raise it if the wave looks jerky)
POSE_MOVE_TIME = 1.5  # seconds for the big moves (rest / raised / off)

# NEW gestures - small moves around REST_POSE. NOT tested on your arm yet:
# run `--test gesture` in dry run, then --live with your hand near the power switch.
# If a move looks too big/small, change the amplitude (servo units, 100 = ~24 deg).
# If a nod looks like it goes the wrong way, make NOD_AMPLITUDE negative.
NOD_AMPLITUDE = 60  # servo 4 (wrist) up/down around rest
SHAKE_AMPLITUDE = 100  # servo 1 (base) left/right around rest
# | SWAY_AMPLITUDE = 120     # servo 1 (base) slow side to side (dance / song)
NOD_TIMES = 2
SHAKE_TIMES = 3
# Seconds a gesture is pretended to take when there is no arm connected
GESTURE_FALLBACK = {
    "wave": 5.0,
    "nod": 2.0,
    "shake": 2.5,
    "sway": 2.7,
    "pick_ball": 0.7,
    "clap": 2.2,
}

# How moves are sent: "rclpy" (fast, default) or "cli" (ros2 topic pub, slower fallback)
ARM_BACKEND = "rclpy"
CLI_MIN_DURATION = 1.2  # cli backend: minimum servo glide time (CLI start-up lag)

# Voice engine: "kokoro" or "espeak". Override on the command line with --tts.
# With "kokoro", espeak-ng is still used as an automatic fallback if Kokoro is
# missing or errors. With "espeak", Kokoro is never loaded.
TTS_ENGINE = "kokoro"

# Kokoro voice settings
KOKORO_VOICE = "af_heart"
KOKORO_LANG = "a"  # "a" = American English
KOKORO_SPEED = 1.0
KOKORO_RATE = 24000  # Kokoro output sample rate
KOKORO_PRECACHE = True  # pre-generate the fixed phrases in the background after start
SPEAKER_DEVICE = (
    None  # None = default output; or an index/name from `python3 -m sounddevice`
)
TTS_PRONUNCIATION = {
    "JetArm": "Jet Arm",
    "Q1": "Q one",
    "2027": "twenty twenty seven",
}  # spoken spelling fixes (both engines)
# Kokoro only: respellings so the phrase is read as intended.
KOKORO_LEXICON = {
    "Carpe Diem": "Karpay Deeum",
    "Carpe diem": "Karpay Deeum",
    "demos": "Daymohs",
}
READY_LINE = "Hello! I am JetArm, ready to greet you."
CAMERA = (
    "0" if os.name == "nt" else "ros:/depth_cam/rgb/image_raw"
)  # "hi jet arm" camera
CAMERA_WAIT = 8.0  # seconds to wait for the camera to start
SWEEP_PHOTOS = 10  # "hi jet arm": at most this many photos during the sweep
SWEEP_LEFT_PAN = 300  # servo 1 (base) at the left end of the sweep
SWEEP_RIGHT_PAN = (
    700  # servo 1 (base) at the right end; swap the two if it turns the wrong way
)
SWEEP_STEP_TIME = 0.6  # seconds per move between photo stops
SWEEP_LOOK_UP = 60  # servo 4 (wrist) added during the sweep so the camera looks up; same sign as NOD_AMPLITUDE
AWARDS_FILE = Path(__file__).resolve().parent / "awards_show.yaml"
AWARD_PAUSE = 2.0  # seconds of suspense before each winner is read out
# Gesture names used in awards_show.yaml -> the moves this script already has (None = no move)
AWARD_GESTURES = {
    "LOOK_AUDIENCE": None,
    "EXPLAIN_GESTURE": "nod",
    "DRUMROLL_TAP": "nod",
    "POINT_SCREEN": "wave",
    "CLAP_APPLAUSE": "wave",
    "GENTLE_BOW": "nod",
}
# ---- Tambola (housie) ----
TAMBOLA_PORT = int(os.environ.get("TOMBOLA_PORT", "8000"))  # big screen: --screen
TAMBOLA_HTML = Path(__file__).resolve().parent / "jet_arm_tambola_1.html"
TAMBOLA_MAX = 90
TAMBOLA_PAUSE_EVERY = 15  # event break after every 15 numbers
TAMBOLA_SAY_ORDER = "number_first"  # or "phrase_first": "Buckle my shoe. Number 32."
TAMBOLA_PAUSE_TEXT = "Pause! Event time. Please enjoy the event. Say resume when we continue the tombola."
TAMBOLA_RESUME_TEXT = "Welcome back! Let us continue the tombola."
TAMBOLA_WINNER_TEXT = "Congratulations to the winner! Let us all clap for you!"
TAMBOLA_PAUSE_TEXT_FIRST = "Pause for the event. Say resume when you are ready."
# Wrist (servo 5) and gripper (servo 10) only. Tune these on your arm.
PICK_POSE = {5: 455, 10: 470}  # small wrist dip + gripper closes on the ball
PICK_TIME = 0.35
CLAP_OPEN, CLAP_CLOSE = 620, 340  # gripper (10) for clapping
CLAP_TIMES = 5
# True = start awake (arm to rest pose + hello). False = start ASLEEP and wait for "hey jet arm" (or the u key).
START_AWAKE = False

# espeak-ng voice: -s speed (words/min), -p pitch 0-99, -a volume 0-200
TTS_VOICE = "en-us"
TTS_SPEED = 150
TTS_PITCH = 75
TTS_VOLUME = 120

# Sound effects (generated in code, no files needed); used by tambola
SFX_ENABLED = True
SFX_RATE = 24000
SFX_VOLUME = 0.6  # 0.0 - 1.0, turn down if the speaker crackles

# Clock: the buddy reads the system clock in UTC and adds this offset, so the time it
# speaks is always India time, whatever time zone Linux is set to. IST = UTC+5:30, no daylight saving.
TIMEZONE_OFFSET = timedelta(hours=5, minutes=30)

# ===== [OFF] crowd meter, Simon Says and jokes config - kept for later (remove the leading '#| ' to switch it on) =====
# Crowd energy meter ("make some noise")
# | CROWD_SECONDS = 6.0        # how long the crowd gets to make noise
# | CROWD_RANGE_DB = 40.0      # dB above the room noise that lifts the arm to the top (lower = more sensitive)
# | CROWD_MARGIN_DB = 4.0      # ignore the first few dB above the room noise (raise it if the arm twitches by itself)
# | CROWD_STEP = 0.2           # seconds between arm updates

# Simon Says memory game
# | SIMON_MOVES = ["left", "right", "up", "down"]
# | SIMON_START_LENGTH = 2     # moves to remember in round 1 (grows by 1 each round)
# | SIMON_ROUNDS = 5           # rounds to win the game
# | SIMON_LIVES = 2            # wrong answers allowed before game over
# | SIMON_TURN = 150           # servo 1 (base) units for left / right
# | SIMON_WRIST = 80           # servo 4 (wrist) units for up / down
# | SIMON_FLIP_LR = False      # set True if "left" moves to the right from where people stand
# | SIMON_FLIP_UD = False      # set True if "up" actually moves down

# Jokes
# | DATA_DIR = Path(__file__).resolve().parent / "data"
# | JOKES_FILE = DATA_DIR / "jokes.txt"  # one joke per line, "setup | punchline"
# | ONLINE_JOKES = True                  # fetch a fresh joke in the background when wifi works
# | ONLINE_JOKE_URL = "https://icanhazdadjoke.com/"

# ------------------------------------------------------------------------

log = logging.getLogger("buddy")

# What the mic listens for. First matching intent wins, so keep specific ones first.
# Wake word / sleep command first, then the greetings, then the two questions.
# ===== [OFF] all the other intents (how old, name, who made you, time, sing, play a game, noise meter, compliment, joke, thanks, bye) - kept for later (remove the leading '#| ' to switch it on) =====
TAMBOLA_INTENTS = [
    ("tambola_welcome", ["welcome"]),
    ("tambola_start", ["start tombola"]),
    ("tambola_next", ["next number"]),
    ("tambola_previous", ["previous number"]),
    ("tambola_repeat", ["repeat number"]),
    ("tambola_pause", ["pause"]),
    ("tambola_resume", ["resume"]),
    ("tambola_clap", ["clap"]),
    ("tambola_winner", ["we have a winner"]),
    ("tambola_stop", ["stop tombola"]),
]
INTENTS = []  # filled from the content file by load_content()
GRAMMAR = []
SCRIPT = []  # scripted host cues: (intent, phrases, robot reply, gesture)
SCRIPT_CUES = set()
DEFAULT_CONTENT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "jetarm_content.py"
)


def load_content(path):
    """Load INTENTS and POOLS from a content file and rebuild GRAMMAR."""
    global INTENTS, POOLS, GRAMMAR, SCRIPT, SCRIPT_CUES
    spec = importlib.util.spec_from_file_location("jetarm_content", path)
    if spec is None:
        raise SystemExit(f"Cannot load content file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    POOLS = module.POOLS
    INTENTS = list(module.INTENTS) + TAMBOLA_INTENTS  # appended last: greeter phrases win
    GRAMMAR = [p for _, phrases in INTENTS for p in phrases] + ["[unk]"]
    SCRIPT = getattr(module, "SCRIPT", [])
    SCRIPT_CUES = {s[0] for s in SCRIPT}
    i = ALL_INTENTS.index("sleep")
    ALL_INTENTS[i:i] = [s[0] for s in SCRIPT]


# | INTENTS = [
# |     ("morning", ["good morning"]),
# |     ("afternoon", ["good afternoon"]),
# |     ("evening", ["good evening"]),
# |     ("night", ["good night"]),
# |     ("how_old", ["how old are you"]),
# |     ("how_are_you", ["how are you"]),
# |     ("name", ["what is your name"]),
# |     ("what_can_you_do", ["what can you do"]),
# |     ("who_made_you", ["who made you"]),
# |     ("robot", ["are you a robot"]),
# |     ("time", ["what is the time", "what time is it"]),
# |     ("sing", ["sing a song", "sing"]),
# |     ("simon", ["play a game"]),
# |     ("crowd", ["make some noise", "how loud"]),
# |     ("compliment", ["you are cool", "you are awesome", "you are amazing", "you are great"]),
# |     ("joke", ["tell me a joke", "joke"]),
# |     ("thanks", ["thank you", "thanks"]),
# |     ("bye", ["goodbye", "bye"]),
# |     ("hello", ["hello", "hi", "hey"]),
# | ]
# | GRAMMAR = [p for _, phrases in INTENTS for p in phrases] + SIMON_MOVES + ["[unk]"]

# Greeting intents are checked against the clock (see Buddy._greet)
GREETING_INTENTS = {"morning", "afternoon", "evening", "night", "greet"}

# Pools of answers. Each time an intent fires, a different line is used; a line only
# comes back after all the others in its pool have been used (see Picker).
POOLS = {}
PERIOD_PHRASE = {
    "morning": "morning",
    "afternoon": "afternoon",
    "evening": "evening",
    "night": "night time",
}

# ===== [OFF] joke lines - kept for later (remove the leading '#| ' to switch it on) =====
# | JOKE_INTROS = ["Here is one for you.", "Okay, get ready.", "Let me think of a good one.",
# |                "Oh, I have a good one.", "Warning, a joke is loading."]
# | JOKE_REACTIONS = ["Ha ha ha.", "Thank you, I will be here all day.", "I have more, just ask.",
# |                   "I laughed so you do not have to.", "I will be here all week. Tip your robot."]

# Seeded into data/jokes.txt the first time. Edit that file to add your own.
# | BUILTIN_JOKES = [
# |     "Why do programmers prefer dark mode? | Because light attracts bugs.",
# |     "Why did the developer go broke? | Because he used up all his cache.",
# |     "How many programmers does it take to change a light bulb? | None. That is a hardware problem.",
# |     "Why do Java developers wear glasses? | Because they do not see sharp.",
# |     "There are only 10 kinds of people in the world. | Those who understand binary, and those who do not.",
# |     "A SQL query walks into a bar, walks up to two tables and asks | Can I join you?",
# |     "Why was the robot never afraid? | Because it had nerves of steel.",
# |     "What is a robot's favourite snack? | Microchips.",
# |     "Why did the robot arm get promoted? | Because it always knew how to handle things.",
# |     "I would tell you a UDP joke | but you might not get it.",
# | ]


# ------------------------------- clock helpers -------------------------------

_CLOCK_OFFSET = timedelta(0)


def true_now():
    """India time (system UTC clock + TIMEZONE_OFFSET), as a plain datetime."""
    return (datetime.now(timezone.utc) + TIMEZONE_OFFSET).replace(tzinfo=None)


def get_now():
    """India time, or the pretend time set with --time (the clock keeps ticking)."""
    return true_now() + _CLOCK_OFFSET


def set_fake_time(hhmm):
    global _CLOCK_OFFSET
    try:
        h, m = (int(x) for x in hhmm.split(":"))
        real = true_now()
        target = real.replace(hour=h, minute=m, second=0, microsecond=0)
    except ValueError:
        raise SystemExit("--time must look like HH:MM, for example 15:30")
    _CLOCK_OFFSET = target - real


def period_for(hour):
    """morning 05-11, afternoon 12-16, evening 17-20, night 21-04."""
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


# ===== [OFF] spoken time and date (for the time answer) - kept for later (remove the leading '#| ' to switch it on) =====
# | def spoken_time(now):
# |     h = now.hour % 12 or 12
# |     return f"{h}:{now.minute:02d} {'A M' if now.hour < 12 else 'P M'}"


# | def spoken_date(now):
# |     return f"{now.strftime('%A')}, {now.day} {now.strftime('%B')} {now.year}"


# ------------------------------ no-repeat picker ------------------------------


class Picker:
    """Shuffle-bag: every line in a pool is used once before any line repeats,
    and the same line never plays twice in a row."""

    def __init__(self):
        self.bags = {}
        self.last = {}

    def pick(self, key, options):
        bag = self.bags.get(key)
        if not bag:
            bag = list(options)
            random.shuffle(bag)
            if len(bag) > 1 and bag[-1] == self.last.get(key):
                bag[0], bag[-1] = bag[-1], bag[0]
            self.bags[key] = bag
        item = bag.pop()
        self.last[key] = item
        return item


# ------------------------------- mic loudness -------------------------------


class LevelMeter:
    """Running loudness of the microphone in dBFS (about -90 = silent, 0 = maximum).
    Updated by the mic loop all the time, even while the buddy is busy."""

    def __init__(self):
        self.level = -90.0
        self.ready = False

    def update(self, samples):
        import numpy as np

        if len(samples) == 0:
            return
        x = samples.astype("float32") / 32768.0
        rms = float(np.sqrt(np.mean(x * x)))
        db = float(20.0 * np.log10(rms + 1e-9))
        self.level = db if not self.ready else 0.5 * self.level + 0.5 * db
        self.ready = True


METER = LevelMeter()


# ------------------------------- speech out -------------------------------


def find_working_speaker_device():
    """Output device from audio_player.py: sysdefault first (ALSA resamples for us),
    then the default output, then any USB output, then any output."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        for idx, d in enumerate(devices):
            if (
                d.get("max_output_channels", 0) > 0
                and "sysdefault" in d.get("name", "").lower()
            ):
                return idx
        default_out = sd.default.device[1]
        if default_out is not None and default_out >= 0:
            if sd.query_devices(default_out).get("max_output_channels", 0) > 0:
                return default_out
        for idx, d in enumerate(devices):
            if (
                d.get("max_output_channels", 0) > 0
                and "usb" in d.get("name", "").lower()
            ):
                return idx
        for idx, d in enumerate(devices):
            if d.get("max_output_channels", 0) > 0:
                return idx
    except Exception:
        pass
    return None


def speaker_device():
    """SPEAKER_DEVICE if you set one, otherwise the auto-detected output."""
    return find_working_speaker_device()


def find_working_mic_device() -> Optional[object]:
    """Finds preferred input microphone (prefers Hiwonder circular mic array XFM-DP, then sysdefault)."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        # 1. Prefer Hiwonder circular mic array (XFM-DP-V0.0.18 / ring_mic)
        for idx, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0:
                name = d.get("name", "").lower()
                if "xfm" in name or "ring" in name:
                    return idx
        # 2. Next prefer sysdefault / default
        for idx, d in enumerate(devices):
            if (
                d.get("max_input_channels", 0) > 0
                and "sysdefault" in d.get("name", "").lower()
            ):
                return idx
        def_in = sd.default.device[0]
        if def_in is not None and def_in >= 0:
            if sd.query_devices(def_in).get("max_input_channels", 0) > 0:
                return def_in
    except Exception:
        pass
    return None


class Voice:
    """Text to speech. Engine is "kokoro" or "espeak".

    "kokoro": Kokoro first; espeak-ng if Kokoro is missing or fails.
    "espeak": espeak-ng only (Kokoro is never loaded).
    """

    MAX_CACHE = 400

    def __init__(self, engine=TTS_ENGINE):
        self.engine = engine
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        log.info("Speaker output device: %s", speaker_device())
        self.kokoro = None
        self.cache = {}  # text -> float32 audio
        self.fail_count = 0
        self.muted = False  # speaker mute: say() becomes silent
        self.gen_lock = threading.Lock()  # one Kokoro generation at a time
        self._proc = None  # running espeak-ng process, so stop() can kill it
        self._stop_evt = threading.Event()  # wakes the no-engine wait in _say_espeak
        if engine == "kokoro":
            try:
                from kokoro import KPipeline

                log.info("Loading Kokoro voice...")
                self.kokoro = KPipeline(lang_code=KOKORO_LANG)
            except Exception as e:
                log.warning("Kokoro not available (%s) - using espeak-ng", e)
        else:
            log.info("Using espeak-ng voice (Kokoro disabled)")
        if not self.kokoro and not self.exe:
            log.warning(
                "No voice engine found (sudo apt install espeak-ng). Speech will only be printed."
            )

    # ---- Kokoro ----
    def _synth(self, text):
        import numpy as np

        spoken = text
        for k, v in TTS_PRONUNCIATION.items():
            spoken = spoken.replace(k, v)
        for k, v in KOKORO_LEXICON.items():
            spoken = spoken.replace(k, v)
        chunks = []
        with self.gen_lock:
            for _gs, _ps, audio in self.kokoro(
                spoken, voice=KOKORO_VOICE, speed=KOKORO_SPEED
            ):
                if audio is None:
                    continue
                if hasattr(audio, "detach"):  # torch tensor
                    audio = audio.detach().cpu().numpy()
                chunks.append(np.asarray(audio, dtype="float32"))
        if not chunks:
            raise RuntimeError("Kokoro returned no audio")
        return np.concatenate(chunks)

    def _say_kokoro(self, text):
        import sounddevice as sd

        audio = self.cache.get(text)
        if audio is None:
            audio = self._synth(text)
            if len(self.cache) < self.MAX_CACHE:
                self.cache[text] = audio
        sd.play(audio, samplerate=KOKORO_RATE, device=speaker_device())
        sd.wait()  # block until finished

    def prewarm(self, texts):
        """Generate fixed phrases in the background so they play instantly later."""
        if not self.kokoro:
            return

        def run():
            for t in texts:
                if t in self.cache or len(self.cache) >= self.MAX_CACHE:
                    continue
                try:
                    self.cache[t] = self._synth(t)
                except Exception as e:
                    log.info("Voice pre-cache stopped (%s)", e)
                    return
            log.info("Voice cache ready (%d phrases)", len(self.cache))

        threading.Thread(target=run, daemon=True).start()

    # ---- espeak-ng ----
    def _say_espeak(self, text):
        spoken = text
        for k, v in TTS_PRONUNCIATION.items():
            spoken = spoken.replace(k, v)
        if not self.exe:
            self._stop_evt.wait(min(4.0, len(text) / 15))
            return
        if shutil.which("aplay"):
            # espeak-ng writes WAV to stdout; aplay plays it on sysdefault (audio_player.py)
            espeak = subprocess.Popen(
                [
                    self.exe,
                    "-v",
                    TTS_VOICE,
                    "-s",
                    str(TTS_SPEED),
                    "-p",
                    str(TTS_PITCH),
                    "-a",
                    str(TTS_VOLUME),
                    "--stdout",
                    spoken,
                ],
                stdout=subprocess.PIPE,
            )
            self._proc = espeak
            player = subprocess.Popen(
                ["aplay", "-q", "-D", "sysdefault"], stdin=espeak.stdout
            )
            espeak.stdout.close()
            player.wait()
            espeak.wait()
            self._proc = None
            return
        self._proc = subprocess.Popen(
            [
                self.exe,
                "-v",
                TTS_VOICE,
                "-s",
                str(TTS_SPEED),
                "-p",
                str(TTS_PITCH),
                "-a",
                str(TTS_VOLUME),
                spoken,
            ],
            stderr=subprocess.PIPE,
            text=True,
        )
        _, err = self._proc.communicate()
        self._proc = None
        if err.strip():
            log.debug("espeak stderr: %s", err.strip())

    def stop(self):
        """Cut the sentence that is playing now (used by the v mute key)."""
        self._stop_evt.set()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        proc = self._proc
        if proc and proc.poll() is None:
            proc.kill()

    def say(self, text):
        log.info("SAY: %s", text)
        if self.muted:
            return
        self._stop_evt.clear()
        if self.kokoro and self.fail_count < 3:
            try:
                self._say_kokoro(text)
                self.fail_count = 0
                return
            except Exception as e:
                self.fail_count += 1
                note = " - Kokoro disabled for this run" if self.fail_count >= 3 else ""
                log.warning("Kokoro failed (%s) - using espeak-ng%s", e, note)
        self._say_espeak(text)


def _flatten(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _flatten(y)


def fixed_phrases():
    """Every line the buddy says that does not change, for pre-caching."""
    out = [READY_LINE]
    for lines in POOLS.values():  # lines with {templates} are filled in at run time
        out += [s for s in _flatten(lines) if "{" not in s]
    return out


# ------------------------------- sound effects -------------------------------


def _norm(np, a, peak=0.9):
    m = float(np.max(np.abs(a))) or 1.0
    return (a / m * peak).astype("float32")


def make_applause():
    """A crowd of random claps that swells and fades."""
    import numpy as np

    rng = np.random.default_rng(11)
    dur = 2.6
    n = int(dur * SFX_RATE)
    out = np.zeros(n)
    times = rng.beta(2.0, 3.0, size=300) * dur * 0.95
    for tt in times:
        s = int(tt * SFX_RATE)
        length = min(int(rng.uniform(0.012, 0.035) * SFX_RATE), n - s)
        if length <= 0:
            continue
        decay = np.exp(-np.arange(length) / (length / 4))
        out[s : s + length] += rng.standard_normal(length) * decay * rng.uniform(0.3, 1.0)
    t = np.arange(n) / SFX_RATE
    fade = np.clip((dur - t) / 0.8, 0.0, 1.0)
    out += rng.standard_normal(n) * 0.10 * fade
    out = np.convolve(out, np.ones(3) / 3, mode="same")
    return _norm(np, out, 0.85)


def make_jingle():
    """Short happy arpeggio (tambola fanfare)."""
    import numpy as np

    sr = SFX_RATE
    notes = [(523.25, 0.14), (659.25, 0.14), (783.99, 0.14), (1046.5, 0.45)]
    parts = []
    for freq, dur in notes:
        n = int(dur * sr)
        t = np.arange(n) / sr
        tone = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
        env = np.minimum(1.0, t / 0.005) * np.exp(-t / (dur * 0.8))
        parts.append(tone * env)
    return _norm(np, np.concatenate(parts), 0.8)


SFX_BUILDERS = {"applause": make_applause, "jingle": make_jingle}


class SoundFX:
    """Plays generated sound effects, one at a time (blocking)."""

    def __init__(self):
        self.cache = {}

    def play(self, name):
        if not SFX_ENABLED:
            return
        try:
            import sounddevice as sd

            audio = self.cache.get(name)
            if audio is None:
                audio = SFX_BUILDERS[name]()
                self.cache[name] = audio
            log.info("SFX: %s", name)
            sd.play(audio * SFX_VOLUME, samplerate=SFX_RATE, device=speaker_device())
            sd.wait()
        except Exception as e:
            log.warning("Sound effect '%s' failed (%s)", name, e)


# ===== [OFF] laugh, rimshot and jokes - kept for later (remove the leading '#| ' to switch it on) =====


# | def make_laugh():
# |     """Six falling 'ha' bursts."""
# |     import numpy as np
# |     rng = np.random.default_rng(7)
# |     parts = []
# |     f0 = 270.0
# |     for i in range(6):
# |         dur = 0.11
# |         n = int(dur * SFX_RATE)
# |         t = np.arange(n) / SFX_RATE
# |         f = (f0 + rng.uniform(-12, 12)) * (1 - 0.25 * t / dur)
# |         phase = 2 * np.pi * np.cumsum(f) / SFX_RATE
# |         voice = sum(np.sin(k * phase) / k for k in (1, 2, 3, 4))
# |         breath = rng.standard_normal(n) * 0.15
# |         env = np.sin(np.pi * t / dur) ** 2
# |         parts.append((voice + breath) * env * (1.0 - 0.07 * i))
# |         parts.append(np.zeros(int(0.07 * SFX_RATE)))
# |         f0 -= 12
# |     return _norm(np, np.concatenate(parts))


# | def make_rimshot():
# |     """Ba-dum-tss: tom, snare, cymbal."""
# |     import numpy as np
# |     rng = np.random.default_rng(3)
# |     sr = SFX_RATE

# |     def tom(f0, f1, dur):
# |         n = int(dur * sr)
# |         t = np.arange(n) / sr
# |         f = f1 + (f0 - f1) * np.exp(-t * 30)
# |         return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.08)

# |     def snare():
# |         n = int(0.2 * sr)
# |         t = np.arange(n) / sr
# |         return rng.standard_normal(n) * np.exp(-t / 0.05) * 0.7 + tom(230, 180, 0.2)[:n] * 0.6

# |     def cymbal():
# |         n = int(1.0 * sr)
# |         t = np.arange(n) / sr
# |         return np.diff(rng.standard_normal(n), prepend=0.0) * np.exp(-t / 0.22) * 0.6

# |     buf = np.zeros(int(1.5 * sr))

# |     def mix(snd, at):
# |         s = int(at * sr)
# |         e = min(len(buf), s + len(snd))
# |         buf[s:e] += snd[:e - s]

# |     mix(tom(160, 110, 0.25), 0.00)
# |     mix(snare(), 0.18)
# |     mix(cymbal(), 0.45)
# |     return _norm(np, buf)


# --------------------------------- jokes ---------------------------------

# | def split_joke(joke):
# |     """Return (setup, punchline or None)."""
# |     if "|" in joke:
# |         a, b = joke.split("|", 1)
# |         return a.strip(), b.strip()
# |     i = joke.find("?")
# |     if 0 < i < len(joke) - 1:
# |         return joke[: i + 1].strip(), joke[i + 1:].strip()
# |     return joke.strip(), None


# | class JokeBook:
# |     """Fresh online joke when possible, otherwise saved file + pyjokes. Online jokes are saved."""

# |     def __init__(self, path):
# |         self.path = path
# |         self.lock = threading.Lock()
# |         self.prefetched = None
# |         self.recent = collections.deque(maxlen=6)
# |         path.parent.mkdir(parents=True, exist_ok=True)
# |         if not path.exists():
# |             header = "# One joke per line. Use 'setup | punchline'. Add your own!\n"
# |             path.write_text(header + "\n".join(BUILTIN_JOKES) + "\n", encoding="utf-8")
# |         if ONLINE_JOKES:
# |             self.prefetch()

# |     def prefetch(self):
# |         threading.Thread(target=self._fetch, daemon=True).start()

# |     def _fetch(self):
# |         try:
# |             req = urllib.request.Request(
# |                 ONLINE_JOKE_URL,
# |                 headers={"Accept": "application/json", "User-Agent": "JetArm roadshow demo"},
# |             )
# |             with urllib.request.urlopen(req, timeout=3) as r:
# |                 joke = " ".join(json.load(r).get("joke", "").split())
# |         except Exception as e:  # no wifi, timeout, blocked...
# |             log.info("Online joke not available (%s) - using saved jokes", e)
# |             return
# |         if joke:
# |             with self.lock:
# |                 self.prefetched = joke

# |     def _saved(self):
# |         lines = self.path.read_text(encoding="utf-8").splitlines()
# |         return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]

# |     def _save(self, joke):
# |         if joke.lower() in (j.lower() for j in self._saved()):
# |             return
# |         with self.path.open("a", encoding="utf-8") as f:
# |             f.write(joke + "\n")
# |         log.info("Saved new joke to %s", self.path)

# |     def get(self):
# |         with self.lock:
# |             joke, self.prefetched = self.prefetched, None
# |         if joke:
# |             self._save(joke)
# |             if ONLINE_JOKES:
# |                 self.prefetch()
# |         else:
# |             pool = self._saved()
# |             try:
# |                 import pyjokes
# |                 pool += [pyjokes.get_joke() for _ in range(3)]
# |             except Exception:
# |                 pass
# |             fresh = [j for j in pool if j not in self.recent] or pool
# |             joke = random.choice(fresh)
# |         self.recent.append(joke)
# |         return split_joke(joke)


# ----------------------------------- arm -----------------------------------


def pose_shift(base, shifts):
    """Copy of a pose with some servos moved by +/- units (kept inside 0-1000)."""
    p = dict(base)
    for k, v in shifts.items():
        p[k] = max(0, min(1000, p[k] + v))
    return p


# ===== [OFF] arm helpers for the crowd meter and Simon Says - kept for later (remove the leading '#| ' to switch it on) =====
# | def lerp_pose(a, b, t):
# |     """Pose a fraction t (0-1) of the way from pose a to pose b, same servo path as a real move."""
# |     return {k: int(round(a[k] + (b[k] - a[k]) * t)) for k in a}


# | def simon_pose(move):
# |     lr = -1 if SIMON_FLIP_LR else 1
# |     ud = -1 if SIMON_FLIP_UD else 1
# |     shifts = {"left": {1: -SIMON_TURN * lr}, "right": {1: SIMON_TURN * lr},
# |               "up": {4: SIMON_WRIST * ud}, "down": {4: -SIMON_WRIST * ud}}[move]
# |     return pose_shift(REST_POSE, shifts)


class Arm:
    """Moves the servos. In dry-run mode it only logs.

    backend "rclpy" : publishes directly from Python (fast, default).
    backend "cli"   : sends each move with `ros2 topic pub` (no rclpy in this process).
                      Slower per move (~1 s); a fallback in case rclpy misbehaves.
                      Gestures look slow with this backend - prefer rclpy.
    """

    def __init__(self, dry_run, backend="cli"):
        self.dry_run = dry_run
        self.backend = backend
        self.node = None
        self._rclpy = None
        if backend == "cli":
            if not dry_run and not shutil.which("ros2"):
                raise RuntimeError(
                    "'ros2' command not found - source your ROS2 setup.zsh first"
                )
            return
        import rclpy
        from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
        from std_srvs.srv import Trigger

        self._rclpy = rclpy
        self._ServoPosition = ServoPosition
        self._ServosPosition = ServosPosition
        rclpy.init()
        self.node = rclpy.create_node("jetarm_buddy")
        self.pub = self.node.create_publisher(ServosPosition, SERVO_TOPIC, 1)
        client = self.node.create_client(Trigger, "/ros_robot_controller/init_finish")
        if not client.wait_for_service(timeout_sec=5.0):
            msg = "Servo controller not found - is 'ros2 launch sdk jetarm_sdk.launch.py' running?"
            if not dry_run:
                self.close()
                raise RuntimeError(msg)
            log.warning(msg)
        # No rclpy.spin thread on purpose: we only publish, which needs no spinning.
        # A spin thread still running while the node is destroyed at exit was the
        # cause of the segfault right after the last move.

    def move(self, pose, duration):
        """Send {servo_id: position} and block until the move should be done."""
        if self.dry_run:
            log.info("[dry run] move %s over %.2fs", pose, duration)
            time.sleep(duration)
            return
        t0 = time.monotonic()
        if self.backend == "cli":
            # The CLI takes about a second to start, so make the servos glide for at
            # least that long; otherwise a fast swing would look like a jerk.
            d = max(float(duration), CLI_MIN_DURATION)
            items = ", ".join(
                f"{{id: {i}, position: {int(p)}}}" for i, p in pose.items()
            )
            yaml = f"{{duration: {d}, position: [{items}]}}"
            log.debug("ros2 topic pub %s", yaml)
            subprocess.run(
                [
                    "ros2",
                    "topic",
                    "pub",
                    "-t",
                    "3",
                    "-r",
                    "20",
                    SERVO_TOPIC,
                    "ros_robot_controller_msgs/msg/ServosPosition",
                    yaml,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        else:
            log.debug("1 building msg")
            msg = self._ServosPosition()
            msg.duration = float(duration)
            log.debug("2 filling positions")
            msg.position = [
                self._ServoPosition(id=i, position=int(p)) for i, p in pose.items()
            ]
            log.debug("3 publishing")
            self.pub.publish(msg)
            log.debug("4 published")
        time.sleep(max(0.0, duration - (time.monotonic() - t0)))

    def go_rest(self):
        log.info("Going to REST_POSE")
        self.move(REST_POSE, POSE_MOVE_TIME)

    def go_off(self):
        log.info("Going to OFF_POSE")
        self.move(OFF_POSE, POSE_MOVE_TIME)

    def wave(self):
        log.info("Waving")
        self.move(RAISED_POSE, POSE_MOVE_TIME)
        for _ in range(WAVE_CYCLES):
            self.move(WAVE_LEFT, WAVE_HALF_PERIOD)
            self.move(WAVE_RIGHT, WAVE_HALF_PERIOD)
        self.move(RAISED_POSE, WAVE_HALF_PERIOD)  # centre the wrist before lowering
        self.move(REST_POSE, POSE_MOVE_TIME)

    def nod(self, times=NOD_TIMES):
        """Yes: wrist up and down around the rest pose."""
        log.info("Nodding")
        up = pose_shift(REST_POSE, {4: NOD_AMPLITUDE})
        down = pose_shift(REST_POSE, {4: -NOD_AMPLITUDE})
        for _ in range(times):
            self.move(up, 0.3)
            self.move(down, 0.3)
        self.move(REST_POSE, 0.4)

    def shake(self, times=SHAKE_TIMES):
        """No: base turns left and right around the rest pose."""
        log.info("Shaking head (no)")
        left = pose_shift(REST_POSE, {1: -SHAKE_AMPLITUDE})
        right = pose_shift(REST_POSE, {1: SHAKE_AMPLITUDE})
        for _ in range(times):
            self.move(left, 0.35)
            self.move(right, 0.35)
        self.move(REST_POSE, 0.4)

    # ===== [OFF] arm sway (used while singing) - kept for later (remove the leading '#| ' to switch it on) =====
    # |     def sway(self, cycles=1):
    # |         """Slow side to side, used while singing. One cycle is about 2.7 s."""
    # |         log.info("Swaying")
    # |         left = pose_shift(REST_POSE, {1: -SWAY_AMPLITUDE})
    # |         right = pose_shift(REST_POSE, {1: SWAY_AMPLITUDE})
    # |         for _ in range(cycles):
    # |             self.move(left, 0.9)
    # |             self.move(right, 0.9)
    # |             self.move(REST_POSE, 0.9)

    def pick_ball(self):
        """Tambola: wrist dips and the gripper closes on the ball, then back to rest."""
        self.move(PICK_POSE, PICK_TIME)
        self.move(REST_POSE, PICK_TIME)

    def clap(self):
        """Tambola: the gripper claps while the wrist stays upright."""
        for _ in range(CLAP_TIMES):
            self.move({5: 500, 10: CLAP_CLOSE}, 0.18)
            self.move({5: 500, 10: CLAP_OPEN}, 0.18)
        self.move(REST_POSE, 0.4)

    def close(self):
        """Release ROS resources in a safe order (publisher, node, then rclpy)."""
        node, self.node = self.node, None
        if not node:
            return
        try:
            node.destroy_publisher(self.pub)
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass


def make_arm(dry_run, backend):
    """Arm, or None when ROS2 is not available and we are only doing a dry run."""
    try:
        return Arm(dry_run, backend)
    except ImportError as e:
        if not dry_run:
            raise
        log.warning("ROS2 not available (%s) - running without an arm", e)
        return None


# ---------------------------------- tambola ----------------------------------

TAMBOLA_LINGO = {
    1: "Kelly's Eye",
    2: "One Little Duck",
    3: "Cup of Tea",
    4: "Knock at the Door",
    5: "Man Alive",
    6: "Tom Mix",
    7: "Lucky Seven",
    8: "Garden Gate",
    9: "Doctor's Orders",
    10: "Prime Minister's Den",
    11: "Two Beautiful Legs",
    12: "One Dozen",
    13: "Unlucky for Some",
    14: "Valentine's Day",
    15: "Young and Keen",
    16: "Sweet Sixteen",
    17: "Dancing Queen",
    18: "Coming of Age",
    19: "Goodbye Teens",
    20: "One Score",
    21: "Royal Salute",
    22: "Two Little Ducks",
    23: "Thee and Me",
    24: "Two Dozen",
    25: "Duck and Dive",
    26: "Republic Day",
    27: "Gateway to Heaven",
    28: "In a State",
    29: "Rise and Shine",
    30: "Dirty Gertie",
    31: "Get Up and Run",
    32: "Buckle My Shoe",
    33: "All the Threes",
    34: "Ask for More",
    35: "Jump and Jive",
    36: "Three Dozen",
    37: "More than Eleven",
    38: "Christmas Cake",
    39: "Steps",
    40: "Life Begins at 40",
    41: "Time for Fun",
    42: "Winnie the Pooh",
    43: "Down on Your Knees",
    44: "Droopy Drawers",
    45: "Halfway There",
    46: "Up to Tricks",
    47: "Four and Seven",
    48: "Four Dozen",
    49: "PC",
    50: "Half a Century",
    51: "Tweak of the Thumb",
    52: "Danny La Rue",
    53: "Stuck in the Tree",
    54: "Clean the Floor",
    55: "Snakes Alive",
    56: "Was She Worth It?",
    57: "Heinz Varieties",
    58: "Make Them Wait",
    59: "Brighton Line",
    60: "Five Dozen",
    61: "Baker's Bun",
    62: "Turn the Screw",
    63: "Tickle Me",
    64: "Red Raw",
    65: "Old Age Pension",
    66: "Clickety Click",
    67: "Made in Heaven",
    68: "Saving Grace",
    69: "Either Way Up",
    70: "Three Score and Ten",
    71: "Bang on the Drum",
    72: "Six Dozen",
    73: "Queen Bee",
    74: "Hit the Floor",
    75: "Diamond Jubilee",
    76: "Trombones",
    77: "Sunset Strip",
    78: "Heaven's Gate",
    79: "One More Time",
    80: "Eight and Blank",
    81: "Stop and Run",
    82: "Straight On Through",
    83: "Time for Tea",
    84: "Seven Dozen",
    85: "Staying Alive",
    86: "Between the Sticks",
    87: "Torquay in Devon",
    88: "Two Fat Ladies",
    89: "Nearly There",
    90: "Top of the Shop",
}
TAMBOLA_CMDS = {i.split("_", 1)[1] for i, _ in TAMBOLA_INTENTS} | {"reset"}

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]  # fmt: skip
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def say_number(n):
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])


def call_sentence(n):
    num = f"Number {say_number(n)}."
    phrase = TAMBOLA_LINGO[n] + "."
    return f"{phrase} {num}" if TAMBOLA_SAY_ORDER == "phrase_first" else f"{num} {phrase}"


def tambola_phrases():
    """Every fixed tambola line, for voice pre-caching."""
    return [call_sentence(n) for n in range(1, TAMBOLA_MAX + 1)] + [
        TAMBOLA_PAUSE_TEXT,
        TAMBOLA_RESUME_TEXT,
        TAMBOLA_WINNER_TEXT,
    ]


class TambolaGame:
    """The draw with pause events. Thread-safe (the big screen reads it from another thread)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.version = 0
        self.reset()

    def reset(self):
        with self.lock:
            self.order = list(range(1, TAMBOLA_MAX + 1))
            random.shuffle(self.order)
            self.pos = -1
            self.called = []
            self.active = False
            self.paused = False
            self.winner = False
            self.completed = False
            self.since_pause = 0
            self.version += 1

    def start(self) -> Optional[str]:
        """None = started, otherwise the reason it cannot."""
        with self.lock:
            if self.completed:
                return "The game is finished."
            if self.winner:
                return "We already have a winner."
            if self.active:
                return "The tombola is already running."
            self.active = True
            self.version += 1
            return None

    def can_call(self) -> Optional[str]:
        with self.lock:
            if self.winner or self.completed:
                return "The game is over."
            if not self.active:
                return "The tombola has not started. Say start tombola first."
            if self.paused:
                return "We are on a break. Say resume when the event is over."
            return None

    def next(self):
        """Returns (number, event_pause_started)."""
        with self.lock:
            self.pos += 1
            n = self.order[self.pos]
            self.called.append(n)
            self.since_pause += 1
            event = False
            if len(self.called) == TAMBOLA_MAX:
                self.completed = True
                self.active = False
            elif self.since_pause == TAMBOLA_PAUSE_EVERY:
                self.paused = True
                self.since_pause = 0
                event = True
            self.version += 1
            return n, event

    def previous(self) -> Optional[int]:
        with self.lock:
            if self.pos <= 0:
                return None
            self.pos -= 1
            self.version += 1
            return self.order[self.pos]

    def current(self) -> Optional[int]:
        with self.lock:
            return self.order[self.pos] if self.pos >= 0 else None

    def set(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)
            self.version += 1

    def snapshot(self) -> dict:
        with self.lock:
            cur = self.order[self.pos] if self.pos >= 0 else None
            return {
                "active": self.active,
                "paused": self.paused,
                "winner": self.winner,
                "completed": self.completed,
                "current": cur,
                "phrase": TAMBOLA_LINGO.get(cur, "") if cur else "",
                "called": list(self.called),
                "count": len(self.called),
                "version": self.version,
                "lingo": {str(k): v for k, v in TAMBOLA_LINGO.items()},
            }


# --------------------------------- behaviour ---------------------------------


_face_engine = None  # loaded on the first "hi jet arm" (the models are large)


def join_names(names):
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def sweep_pans():
    """Base positions for the photo stops, left to right."""
    n = SWEEP_PHOTOS
    step = (SWEEP_RIGHT_PAN - SWEEP_LEFT_PAN) / max(1, n - 1)
    return [round(SWEEP_LEFT_PAN + step * i) for i in range(n)]


def move_pan(arm, pan, duration, look_up=SWEEP_LOOK_UP):
    """Turn the base (servo 1) to pan, the wrist tilted look_up from REST_POSE."""
    if arm:
        arm.move({**pose_shift(REST_POSE, {4: look_up}), 1: pan}, duration)
    else:
        time.sleep(duration)


def scan_faces(source, arm):
    """Sweep the base left to right, one photo per stop. Returns (names recognised, most faces in one photo)."""
    global _face_engine
    import jetarm_face as jf  # the face engine and face memory live there
    import person_follow as pf

    if _face_engine is None:
        _face_engine = jf.make_engine()
    db = jf.FaceDB(jf.FACES_DIR)
    cam = pf.open_camera(source, CAMERA_WAIT)
    names, most, seq = set(), 0, 0
    try:
        for i, pan in enumerate(sweep_pans()):
            move_pan(arm, pan, POSE_MOVE_TIME if i == 0 else SWEEP_STEP_TIME)
            frame, seq = cam.read(seq)
            if frame is None:
                if not cam.ok:
                    break
                continue
            faces = [r for r in _face_engine.detect(frame) if r[2] >= jf.MIN_GREET_FACE]
            most = max(most, len(faces))
            if _face_engine.can_recognize:
                for row in faces:
                    name, _ = db.identify(_face_engine.embed(frame, row))
                    if name:
                        names.add(name)
    finally:
        cam.close()
        move_pan(arm, REST_POSE[1], POSE_MOVE_TIME, look_up=0)
    return names, most


class Buddy:
    """Turns an intent (hello, good morning, ...) into speech + arm motion. One action at a time."""

    def __init__(self, arm, voice, camera=CAMERA):
        self.arm, self.voice, self.camera = arm, voice, camera
        self.awake = (
            threading.Event()
        )  # set = awake, everything works; clear = asleep, only the wake word works
        self.picker = Picker()
        self.lock = threading.Lock()
        self.busy = threading.Event()  # set while talking/waving (mic is ignored)
        self.reset_needed = threading.Event()  # tells the mic loop to flush its buffers
        self.mute_until = 0.0
        self.mic_muted = False  # set by the x key: the mic is ignored
        self.awards_queue = (
            None  # None = no show running; else awards not yet presented
        )
        self.script_next = 0  # index of the next scripted host cue
        self.fx = SoundFX()
        self.tambola = TambolaGame()

    # |         self.answering = threading.Event()     # set while a game waits for the player's answer
    # |         self.answer_q = queue.Queue()          # moves heard by the mic or typed on the keyboard
    # |         self.best_crowd = 0

    def mic_blocked(self):
        # |         if self.answering.is_set():  # a game is waiting for the player: the mic must listen
        # |             return time.monotonic() < self.mute_until
        return (
            self.mic_muted or self.busy.is_set() or time.monotonic() < self.mute_until
        )

    def toggle_mic(self):
        self.mic_muted = not self.mic_muted
        log.info("Mic %s", "MUTED" if self.mic_muted else "ON")

    def toggle_speaker(self):
        self.voice.muted = not self.voice.muted
        if self.voice.muted:
            self.voice.stop()
        log.info("Speaker %s", "MUTED" if self.voice.muted else "ON")

    def pick(self, key):
        return self.picker.pick(key, POOLS[key])

    def do(self, intent):
        # While asleep only the wake word works (voice "hey jet arm", or the u key)
        if not self.awake.is_set() and intent != "wake":
            log.info("Asleep - ignoring '%s' (say 'hey jet arm' to wake me)", intent)
            return
        if not self.lock.acquire(blocking=False):
            log.info("Busy - ignoring '%s'", intent)
            return
        self.busy.set()
        try:
            log.info("Action: %s", intent)
            if intent == "wake":
                self._wake()
            elif intent == "sleep":
                self._sleep()
            elif intent in GREETING_INTENTS:
                self._greet(intent)
            elif intent == "robot":
                self._robot()
            elif intent == "hello":
                self._speak_and_do(self.pick("hello"), "wave")
            elif intent == "introduce":
                self._speak_and_do(self.pick("introduce"), "wave")
            elif intent in ("guests", "agenda"):
                self._speak_and_do(self.pick(intent), "wave")
            elif intent == "face_greet":
                self._face_greet()
            elif intent in SCRIPT_CUES:
                self._script_cue(intent)
            elif intent == "fun_awards":
                self._present_awards()
            elif intent == "next_award":
                self._next_award()
            elif intent.startswith("tambola_"):
                self._tambola(intent[len("tambola_") :])
            # ===== [OFF] other actions - kept for later (remove the leading '#| ' to switch them on) =====
            # |             elif intent == "joke":
            # |                 self._tell_joke()
            # |             elif intent == "simon":
            # |                 self._simon()
            # |             elif intent == "crowd":
            # |                 self._crowd()
            # |             elif intent == "time":
            # |                 self._tell_time()
            # |             elif intent == "sing":
            # |                 self._sing()
            # |             elif intent == "compliment":
            # |                 self._speak_and_do(self.pick("compliment"), "nod")
            # |             elif intent == "bye":
            # |                 self._speak_and_do(self.pick("bye"), "wave")
            # |             elif intent in ("laugh", "applause"):
            # |                 self.fx.play(intent)
            else:  # what_can_you_do  (also: how_are_you, name, thanks, who_made_you, how_old when switched on)
                self._speak_and_do(self.pick(intent))
        except Exception:
            log.exception("Action failed")
        finally:
            self.mute_until = time.monotonic() + 0.8  # let the room echo die down
            self.busy.clear()
            self.reset_needed.set()
            self.lock.release()

    def _script_cue(self, intent):
        """Scripted host cue: answer in order. A later cue skips any missed earlier ones."""
        names = [s[0] for s in SCRIPT]
        k = names.index(intent)
        if k < self.script_next:
            log.info("Script: '%s' already done - ignoring", intent)
            return
        if k > self.script_next:
            log.info("Script: skipping missed cues %s", names[self.script_next : k])
        self.script_next = k + 1
        _, _, reply, gesture = SCRIPT[k]
        self._speak_and_do(reply, gesture)

    # ---- building blocks ----
    def _gesture(self, name):
        if self.arm:
            getattr(self.arm, name)()
        else:
            log.info("[no arm] would %s", name)
            time.sleep(GESTURE_FALLBACK.get(name, 2.0))

    def _speak_and_do(self, text, gesture=None, loop=False):
        """Talk and move at the same time. loop=True repeats the gesture until the
        speech is finished (used for swaying during a song)."""
        t = threading.Thread(target=self.voice.say, args=(text,))
        t.start()
        try:
            if gesture:
                self._gesture(gesture)
                while loop and t.is_alive():
                    self._gesture(gesture)
        finally:
            t.join()

    # ---- behaviours ----
    def _greet(self, said):
        """Greeting that checks the clock. 'greet' = just use the clock."""
        actual = period_for(get_now().hour)
        if said not in ("greet", actual):
            line = self.pick("correction").format(
                said=said, actual=PERIOD_PHRASE[actual]
            )
            log.info("Wrong greeting: said %s, it is %s", said, actual)
            self._speak_and_do(line, "shake")
            time.sleep(0.3)
        self._speak_and_do(self.pick(actual), "wave")

    def _robot(self):
        deny, admit = self.pick("robot")
        self._speak_and_do(deny, "shake")
        time.sleep(0.5)
        self._speak_and_do(admit, "nod")

    def _face_greet(self):
        """'hi jet arm': sweep the base left to right, photo at each stop, greet by name, the rest as 'guys'."""
        try:
            names, most = scan_faces(self.camera, self.arm)
        except Exception:
            log.exception("Face greeting failed - normal hello")
            names, most = set(), 0
        found = sorted(names)
        most = max(most, len(found))
        log.info("Faces in view: %d, recognised: %s", most, found or "none")
        if found and most > len(found):
            line = self.pick("face_mixed").format(names=join_names(found))
        elif found:
            line = self.pick("face_known").format(names=join_names(found))
        else:
            line = self.pick("face_guys" if most > 1 else "hello")
        self._speak_and_do(line, "wave")

    def _wake(self):
        """Wake word heard: lift the arm, wave and welcome everyone. Already awake = just answer."""
        if self.awake.is_set():
            self._speak_and_do(self.pick("ack"), "nod")
            return
        self.awake.set()
        log.info("Awake")
        try:
            if self.arm:
                self.arm.go_rest()  # from the sleeping (off) pose up to the rest pose
            # self._gesture("wave")
        finally:
            pass

    def _present_awards(self):
        """'presenting fun awards': open the show; each 'next award' presents one award."""
        import yaml  # PyYAML, only needed for the awards show

        show = yaml.safe_load(AWARDS_FILE.read_text(encoding="utf-8"))
        self.awards_queue = list(show["awards"])
        self._speak_and_do(f"Welcome to {show['show_title']}!", "wave")
        # self._speak_and_do(show["cohost_intro"], "wave")
        #  self._speak_and_do("Say next award when you are ready for the first one.")
        self._next_award()

    def _next_award(self):
        """'next award': present the next award from the running show."""
        if self.awards_queue is None:
            self._speak_and_do(
                "There is no show running. Say presenting fun awards to start."
            )
            return
        if not self.awards_queue:
            self.awards_queue = None
            self._speak_and_do(
                "That was the last award. Thank you all for coming!", "wave"
            )
            return
        award = self.awards_queue.pop(0)
        self._speak_and_do(f"Our award is for {award['category']}.")
        self._speak_and_do(
            award["intro"], AWARD_GESTURES.get(award.get("intro_gesture"))
        )
        self._speak_and_do(
            award["suspense_phrase"],
            AWARD_GESTURES.get(award.get("suspense_gesture")),
        )
        time.sleep(AWARD_PAUSE)
        self._speak_and_do(
            f"{award['winner']}!", AWARD_GESTURES.get(award.get("reveal_gesture"))
        )
        self._speak_and_do(
            award["outro"], AWARD_GESTURES.get(award.get("outro_gesture"))
        )

    def _tambola_next(self):
        n, event = self.tambola.next()
        if self.tambola.snapshot()["completed"]:
            self._speak_and_do("All ninety numbers are called. Game completed!", "clap")
            self.fx.play("applause")
            return
        self._speak_and_do(call_sentence(n), "pick_ball")
        if event:
            self.voice.say(TAMBOLA_PAUSE_TEXT)

    def _tambola(self, cmd):
        """Tambola command (welcome, start, next, ...): speech, arm and sound through the greeter's own voice."""
        g = self.tambola
        if cmd == "welcome":
            self._speak_and_do(
                "Welcome to the JetArm tombola! Please get your sheets ready.", "clap"
            )
        elif cmd == "start":
            err = g.start()
            if err:
                self.voice.say(err)
            else:
                self.voice.say("Let the tombola begin!")
                self._tambola_next()
        elif cmd == "next":
            err = g.can_call()
            if err:
                self.voice.say(err)
            else:
                self._tambola_next()
        elif cmd == "previous":
            n = g.previous()
            self.voice.say(
                f"The previous number was {say_number(n)}."
                if n
                else "There is no previous number."
            )
        elif cmd == "repeat":
            n = g.current()
            self.voice.say(call_sentence(n) if n else "No number has been called yet.")
        elif cmd == "pause":
            g.set(paused=True)
            self.voice.say(TAMBOLA_PAUSE_TEXT_FIRST)
        elif cmd == "resume":
            if g.winner or g.completed:
                self.voice.say("The game is over.")
            else:
                g.set(paused=False, active=True)
                self._speak_and_do(TAMBOLA_RESUME_TEXT, "pick_ball")
        elif cmd == "clap":
            self._speak_and_do("Let us clap!", "clap")
            self.fx.play("applause")
        elif cmd == "winner":
            g.set(winner=True, active=False)
            self.fx.play("jingle")
            self._speak_and_do(TAMBOLA_WINNER_TEXT, "clap")
            self.fx.play("applause")
        elif cmd == "stop":
            g.set(active=False)
            self.voice.say("Tombola stopped. Thank you for playing.")
        elif cmd == "reset":
            g.reset()
            self.voice.say("New game. Say welcome to begin.")

    def _sleep(self):
        """Sleep command: wave goodbye, sink to the off pose, then only the wake word works."""
        self._speak_and_do(self.pick("sleep"), "wave")
        if self.arm:
            self.arm.go_off()
        self.awake.clear()
        log.info("Asleep - say 'hey jet arm' (or press u) to wake me up")


# ===== [OFF] time answer, singing, jokes, Simon Says and the crowd meter - kept for later (remove the leading '#| ' to switch it on) =====
# |     def _tell_time(self):
# |         now = get_now()
# |         line = self.pick("time").format(t=spoken_time(now), d=spoken_date(now))
# |         self._speak_and_do(line)

# |     def _sing(self):
# |         print("About to speak a sentence")
# |         time.sleep(2)
# |         self.fx.play("jingle")
# |         self._speak_and_do(self.pick("sing"), "sway", loop=True)
# |         time.sleep(0.3)
# |         self.fx.play("applause")

# |     def _tell_joke(self):
# |         self.voice.say(self.picker.pick("joke_intro", JOKE_INTROS))
# |         setup, punch = self.jokes.get()
# |         self.voice.say(setup)
# |         if punch:
# |             time.sleep(1.2)  # comedic pause
# |             self.voice.say(punch)
# |             time.sleep(0.3)
# |             self.fx.play("rimshot")
# |         self.fx.play("laugh")
# |         time.sleep(0.3)
# |         self.voice.say(self.picker.pick("joke_reaction", JOKE_REACTIONS))

# ---- games ----
# |     def on_text(self, text):
# |         """Called by the mic loop for every recognised sentence. True = the game used it."""
# |         if not self.answering.is_set():
# |             return False
# |         for w in text.split():
# |             if w in SIMON_MOVES:
# |                 self.answer_q.put(w)
# |         return True

# |     def _arm_move(self, pose, duration):
# |         if self.arm:
# |             self.arm.move(pose, duration)
# |         else:
# |             time.sleep(duration)

# |     def _simon_show(self, move):
# |         log.info("Simon shows: %s", move)
# |         self._arm_move(simon_pose(move), 0.5)
# |         time.sleep(0.25)
# |         self._arm_move(REST_POSE, 0.5)
# |         time.sleep(0.2)

# |     def _collect_answers(self, n):
# |         """Wait for n moves, spoken or typed (w a s d / 1 2 3 4). Returns the list heard."""
# |         while not self.answer_q.empty():
# |             self.answer_q.get_nowait()
# |         self.mute_until = time.monotonic() + 0.8  # skip the echo of our own "your turn"
# |         self.reset_needed.set()
# |         self.answering.set()
# |         got = []
# |         deadline = time.monotonic() + 6 + 2 * n
# |         try:
# |             while len(got) < n and time.monotonic() < deadline:
# |                 try:
# |                     w = self.answer_q.get(timeout=0.2)
# |                 except queue.Empty:
# |                     continue
# |                 got.append(w)
# |                 log.info("Player said: %s (%d of %d)", w, len(got), n)
# |                 deadline = max(deadline, time.monotonic() + 3.0)
# |         finally:
# |             self.answering.clear()
# |         return got

# |     def _simon(self):
# |         """Memory game: the arm shows a growing sequence, the player repeats it."""
# |         self.voice.say(self.pick("simon_intro"))
# |         lives, length, won = SIMON_LIVES, SIMON_START_LENGTH, 0
# |         while lives > 0 and won < SIMON_ROUNDS:
# |             seq = [random.choice(SIMON_MOVES) for _ in range(length)]
# |             log.info("Simon round %d (lives %d): %s", won + 1, lives, seq)
# |             self.voice.say(self.pick("simon_watch"))
# |             time.sleep(0.3)
# |             for m in seq:
# |                 self._simon_show(m)
# |             self.voice.say(self.pick("simon_turn"))
# |             got = self._collect_answers(len(seq))
# |             log.info("Player answer: %s | expected: %s", got, seq)
# |             if got == seq:
# |                 won += 1
# |                 length += 1
# |                 if won < SIMON_ROUNDS:
# |                     self._speak_and_do(self.pick("simon_right"), "nod")
# |             else:
# |                 lives -= 1
# |                 self._speak_and_do(self.pick("simon_wrong").format(seq=", ".join(seq)), "shake")
# |         if won >= SIMON_ROUNDS:
# |             self.fx.play("applause")
# |             self._speak_and_do(self.pick("simon_win").format(rounds=SIMON_ROUNDS), "wave")
# |         else:
# |             self._speak_and_do(self.pick("simon_lose").format(score=won))

# |     def _crowd(self):
# |         """Crowd energy meter: the louder the room, the higher the arm rises."""
# |         if not METER.ready:
# |             self.voice.say("I cannot hear my microphone right now.")
# |             return
# |         self.voice.say(self.pick("crowd_intro"))
# |         time.sleep(0.8)
# |         readings = []
# |         t_end = time.monotonic() + 1.0   # measure the room's background noise
# |         while time.monotonic() < t_end:
# |             readings.append(METER.level)
# |             time.sleep(0.1)
# |         ambient = sum(readings) / len(readings)
# |         floor = ambient + CROWD_MARGIN_DB
# |         log.info("Room noise %.1f dB, arm starts rising at %.1f dB, tops out at %.1f dB",
# |                  ambient, floor, floor + CROWD_RANGE_DB)
# |         self.voice.say("Three, two, one, go!")
# |         time.sleep(0.6)
# |         shown, peak, vals = 0.0, 0.0, []
# |         end = time.monotonic() + CROWD_SECONDS
# |         last_log = 0.0
# |         while time.monotonic() < end:
# |             lv = max(0.0, min(1.0, (METER.level - floor) / CROWD_RANGE_DB))
# |             vals.append(lv)
# |             peak = max(peak, lv)
# |             shown = max(lv, shown - 0.15)   # rises fast, falls slowly
# |             if time.monotonic() - last_log > 0.6:
# |                 last_log = time.monotonic()
# |                 log.info("Crowd [%-20s] %3d%%", "#" * int(shown * 20), int(shown * 100))
# |             self._arm_move(lerp_pose(REST_POSE, RAISED_POSE, shown), CROWD_STEP)
# |         self._arm_move(REST_POSE, POSE_MOVE_TIME)
# |         score = int(round(100 * (0.6 * peak + 0.4 * (sum(vals) / len(vals)))))
# |         log.info("Crowd energy score: %d", score)
# |         pool = ("crowd_low" if score < 25 else "crowd_mid" if score < 50
# |                 else "crowd_high" if score < 75 else "crowd_max")
# |         if score >= 50:
# |             self.fx.play("applause")
# |         self._speak_and_do(self.pick(pool).format(score=score), "wave" if score >= 75 else None)
# |         if score > self.best_crowd:
# |             if self.best_crowd > 0:
# |                 self.voice.say(self.pick("crowd_record"))
# |             self.best_crowd = score


def power_down(arm, voice):
    """Say a goodbye while the arm sinks to OFF_POSE."""
    talk = threading.Thread(target=voice.say, args=(random.choice(POOLS["sleep"]),))
    talk.start()
    if arm:
        try:
            arm.go_off()
        except Exception:
            log.exception("Could not move to OFF_POSE")
    talk.join()


# ----------------------------- speech in (mic) -----------------------------


def match_intent(text):
    padded = f" {text} "
    for name, phrases in INTENTS:
        if any(f" {p} " in padded for p in phrases):
            return name
    return None


def listen_loop(on_intent, blocked, reset_needed, stop):
    """Offline Vosk, restricted to the small grammar above so short words are reliable."""
    import sounddevice as sd

    import numpy as np
    from vosk import KaldiRecognizer, Model, SetLogLevel

    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    rec = KaldiRecognizer(model, SAMPLE_RATE, json.dumps(GRAMMAR))
    audio_q = queue.Queue()

    def on_audio(indata, frames, time_info, status):
        raw = bytes(indata)
        METER.update(np.frombuffer(raw, dtype=np.int16))
        if not blocked():  # ignore our own voice and servo noise
            audio_q.put(raw)

    mic = find_working_mic_device()
    log.info("Mic device: %s", mic)
    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=2000,
        device=mic,
        dtype="int16",
        channels=1,
        callback=on_audio,
    ):
        log.info(
            "Listening... say: hey jet arm (wake) / hi / hello / good morning / what can you do / "
            "are you a robot / jet arm sleep"
        )
        while not stop.is_set():
            if reset_needed.is_set():
                reset_needed.clear()
                with audio_q.mutex:
                    audio_q.queue.clear()
                rec.Reset()
            try:
                data = audio_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if rec.AcceptWaveform(data):
                text = json.loads(rec.Result()).get("text", "").strip()
                if not text or text == "[unk]":
                    continue
                # |                 if on_text and on_text(text):  # a game is waiting for answers
                # |                     log.info("Heard (game): %r", text)
                # |                     continue
                intent = match_intent(text)
                log.info("Heard: %r -> %s", text, intent)
                if intent:
                    threading.Thread(
                        target=on_intent, args=(intent,), daemon=True
                    ).start()


# ----------------------- tambola big screen (optional) -----------------------


def make_tambola_handler(buddy):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                if not TAMBOLA_HTML.exists():
                    return self._send(404, "text/plain", b"jet_arm_tambola_1.html not found next to this file")
                return self._send(200, "text/html; charset=utf-8", TAMBOLA_HTML.read_bytes())
            if self.path == "/state":
                data = buddy.tambola.snapshot()
                data["mic_muted"] = buddy.mic_muted
                return self._send(200, "application/json", json.dumps(data).encode())
            self._send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.path != "/cmd":
                return self._send(404, "text/plain", b"not found")
            try:
                n = int(self.headers.get("Content-Length", 0))
                cmd = json.loads(self.rfile.read(n) or b"{}").get("cmd", "")
            except Exception:
                return self._send(400, "application/json", b'{"ok":false}')
            ok = cmd in TAMBOLA_CMDS and not buddy.busy.is_set()
            if ok:
                threading.Thread(target=buddy.do, args=(f"tambola_{cmd}",), daemon=True).start()
            self._send(200 if ok else 409, "application/json", json.dumps({"ok": ok}).encode())

    return Handler


def start_tambola_web(buddy):
    server = ThreadingHTTPServer(("0.0.0.0", TAMBOLA_PORT), make_tambola_handler(buddy))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("Tambola big screen: http://localhost:%d (other devices: http://<jetson-ip>:%d)", TAMBOLA_PORT, TAMBOLA_PORT)
    return server


def run_listener(buddy, stop):
    try:
        listen_loop(buddy.do, buddy.mic_blocked, buddy.reset_needed, stop)
    except Exception:
        log.exception(
            "Mic listener stopped (check MODEL_PATH / MIC_DEVICE). Keyboard still works."
        )


# ------------------------------- keyboard -------------------------------

KEYMAP = {
    "u": "wake",
    "s": "sleep",
    "h": "hello",
    "g": "greet",
    "w": "what_can_you_do",
    "r": "robot",
    "i": "introduce",
    "c": "guests",
    "f": "face_greet",
    "1": "tambola_welcome",
    "2": "tambola_start",
    "3": "tambola_next",
    "4": "tambola_previous",
    "5": "tambola_repeat",
    "6": "tambola_pause",
    "7": "tambola_resume",
    "8": "tambola_clap",
    "9": "tambola_winner",
    "0": "tambola_stop",
    "-": "tambola_reset",
    # |     "j": "joke", "y": "how_are_you", "n": "name", "t": "thanks", "b": "bye",
    # |     "c": "who_made_you", "o": "how_old", "d": "time",    # |     "l": "laugh", "p": "applause", "k": "simon", "x": "crowd",
}
# While Simon Says waits for your answer these keys are moves (or say the words)
# | GAME_KEYS = {"a": "left", "d": "right", "w": "up", "s": "down",
# |              "1": "left", "2": "right", "3": "up", "4": "down"}
HELP = (
    "Keys:\n"
    "  u wake up (= hey jet arm) | s sleep (= jet arm sleep)\n"
    "  h hello | m morning | a afternoon | e evening | z night | g greet by clock\n"
    "  w what can you do | r are you a robot | i introduce yourself\n"
    "  c introduce guests | p today's agenda\n"
    "  f face greet (= hi jet arm)\n"
    "  Tambola: 1 welcome | 2 start | 3 next | 4 previous | 5 repeat | 6 pause | 7 resume |\n"
    "           8 clap | 9 winner | 0 stop | - reset game\n"
    "  x mic mute/unmute | v speaker mute/unmute\n"
    "  (while asleep only u works)\n"
    "  ? help | q quit"
)


def key_loop(buddy, stop):
    if not sys.stdin.isatty():
        stop.wait()
        return
    if os.name == "nt":
        _key_loop_windows(buddy, stop)
    else:
        _key_loop_posix(buddy, stop)


def _key_loop_posix(buddy, stop):
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # single keypresses, Ctrl-C still works
        print(HELP)
        while not stop.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            ch = sys.stdin.read(1).lower()
            if ch == "q":
                stop.set()
            # |             elif buddy.answering.is_set() and ch in GAME_KEYS:
            # |                 buddy.answer_q.put(GAME_KEYS[ch])
            elif ch in KEYMAP:
                threading.Thread(
                    target=buddy.do, args=(KEYMAP[ch],), daemon=True
                ).start()
            elif ch == "x":
                buddy.toggle_mic()
            elif ch == "v":
                buddy.toggle_speaker()
            elif ch == "?":
                print(HELP)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _key_loop_windows(buddy, stop):
    print(HELP)
    while not stop.is_set():
        if not msvcrt.kbhit():
            time.sleep(0.05)
            continue
        ch = msvcrt.getwch().lower()
        if ch == "q":
            stop.set()
        elif ch in KEYMAP:
            threading.Thread(target=buddy.do, args=(KEYMAP[ch],), daemon=True).start()
        elif ch == "x":
            buddy.toggle_mic()
        elif ch == "v":
            buddy.toggle_speaker()
        elif ch == "?":
            print(HELP)


# ----------------------------------- tests -----------------------------------

ALL_INTENTS = [  # order matters for --test intents: wake first, sleep last
    "wake",
    "face_greet",
    "greet",
    "what_can_you_do",
    "robot",
    "fun_awards",
    "next_award",
    "sleep",
]


def run_self_check():
    """--test match: checks phrases, clock, pools and the no-repeat picker. No hardware."""
    fails = 0

    def check(label, ok, detail=""):
        nonlocal fails
        print(f"  [{'PASS' if ok else 'FAIL'}] {label} {detail}")
        if not ok:
            fails += 1

    print("Phrase -> intent")
    cases = {
        "hey jet arm": "wake",
        "hey jet": "wake",
        "wake up": "wake",
        "hi jet arm": "face_greet",
        "hi jetarm": "face_greet",
        "hi there": "hello",
        "what can you do": "what_can_you_do",
        "are you a robot": "robot",
        "introduce guests": "guests",
        "present todays agenda": "agenda",
        "presenting fun awards": "fun_awards",
        "present fun awards": "fun_awards",
        "next award": "next_award",
        "start tombola": "tambola_start",
        "next number": "tambola_next",
        "we have a winner": "tambola_winner",
        "present next award": "next_award",
        "year end celebrations": "script_begin",
        "trying to say something": "script_someone",
        "who are you": "script_who",
        "hosted an event before": "script_hosted",
        "neither have i": "script_neither",
        "first on the agenda": "script_agenda",
        "main host here": "script_main_host",
        "tell me a joke": None,
        "sing a song": None,
        "make some noise": None,  # switched off
        "the weather is nice": None,
        "high": None,
    }
    for phrase, expected in cases.items():
        got = match_intent(phrase)
        check(f"{phrase!r}", got == expected, f"-> {got}")

    print("Clock periods")
    for hour, expected in [
        (0, "night"),
        (4, "night"),
        (5, "morning"),
        (11, "morning"),
        (12, "afternoon"),
        (16, "afternoon"),
        (17, "evening"),
        (20, "evening"),
        (21, "night"),
        (23, "night"),
    ]:
        check(f"{hour:02d}:00", period_for(hour) == expected, f"-> {period_for(hour)}")

    print("Every intent has answers")
    special = {"greet", "face_greet", "fun_awards", "next_award"} | SCRIPT_CUES
    for i in ALL_INTENTS:
        check(i, i in special or i in POOLS)
    for _, phrases in INTENTS:
        pass
    mapped = {i for i, _ in INTENTS}
    handled = set(ALL_INTENTS) | {f"tambola_{c}" for c in TAMBOLA_CMDS}
    for i in mapped:
        check(f"mic intent '{i}' is handled", i in handled)
    for key in KEYMAP.values():
        check(f"key action '{key}' is handled", key in handled)

    print("Tambola call sentences")
    check("every number 1-90 has a phrase", all(n in TAMBOLA_LINGO for n in range(1, TAMBOLA_MAX + 1)))
    check("call_sentence(32)", call_sentence(32) == "Number thirty two. Buckle My Shoe.", call_sentence(32))

    print("No-repeat picker (40 picks per pool, never the same line twice in a row)")
    for key, options in POOLS.items():
        p = Picker()
        seq = [p.pick(key, options) for _ in range(40)]
        ok = len(options) < 2 or all(a != b for a, b in zip(seq, seq[1:]))
        check(f"{key} ({len(options)} lines)", ok)

    print("Template pools format correctly")
    now = get_now()
    dummy = dict(said="morning", actual="afternoon", names="Anna")
    bad = []
    for key, lines in POOLS.items():
        for line in _flatten(lines):
            try:
                line.format(**dummy)
            except Exception:
                bad.append(key)
    check("all {templates} fill in", not bad, str(sorted(set(bad))) if bad else "")

    print("India time")
    if _CLOCK_OFFSET == timedelta(0):
        expect = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(
            hours=5, minutes=30
        )
        check(
            "clock = UTC + 5:30",
            abs((get_now() - expect).total_seconds()) < 5,
            f"-> {get_now().strftime('%H:%M')} (system local clock says {datetime.now().strftime('%H:%M')})",
        )
    # |     for m in SIMON_MOVES:
    # |         pose = simon_pose(m)
    # |         check(f"simon pose '{m}' inside 0-1000", all(0 <= v <= 1000 for v in pose.values()))
    # |     check("arm path starts at rest", lerp_pose(REST_POSE, RAISED_POSE, 0.0) == REST_POSE)
    # |     check("arm path ends at raised", lerp_pose(REST_POSE, RAISED_POSE, 1.0) == RAISED_POSE)

    print("Greeting messages (Carpe Diem 2026 in chunks)")
    for key, start in (
        ("hello", None),
        ("morning", "Good morning"),
        ("afternoon", "Good afternoon"),
        ("evening", "Good evening"),
        ("night", "Good night"),
    ):
        pool = POOLS[key]
        check(
            f"{key}: {len(pool)} different lines",
            len(pool) >= 4 and len(set(pool)) == len(pool),
        )
        if start:
            check(
                f"{key}: every line starts with '{start}'",
                all(s.startswith(start) for s in pool),
            )
    all_greetings = " ".join(
        s
        for k in ("hello", "morning", "afternoon", "evening", "night")
        for s in POOLS[k]
    )
    for piece in (
        "Carpe Diem 2026",
        "Ready to experiment with me",
        "seize the day",
        "Bring your ideas",
        "robotic power",
    ):
        check(f"Carpe Diem piece used: {piece!r}", piece in all_greetings)

    print("Wake word and sleep")

    class _QuietVoice:  # stands in for the speaker
        def __init__(self):
            self.said = []

        def say(self, text):
            self.said.append(text)

    qv = _QuietVoice()
    sleeper = Buddy(None, qv)
    sleeper.do("hello")
    sleeper.do("morning")
    check(
        "asleep: hello / good morning are ignored",
        qv.said == [] and not sleeper.awake.is_set(),
    )
    check(
        "keys: u = wake, s = sleep",
        KEYMAP.get("u") == "wake" and KEYMAP.get("s") == "sleep",
    )
    check(
        "wake and sleep answers exist",
        len(POOLS["wake"]) >= 2 and len(POOLS["sleep"]) >= 2 and len(POOLS["ack"]) >= 2,
    )

    print("Vosk vocabulary (are all grammar words known to the model?)")
    words_file = Path(MODEL_PATH) / "graph" / "words.txt"
    if not words_file.exists():
        print(f"  [SKIP] {words_file} not found - check MODEL_PATH")
    else:
        vocab = {
            ln.split()[0]
            for ln in words_file.read_text(errors="ignore").splitlines()
            if ln.strip()
        }
        missing = sorted(
            {w for p in GRAMMAR if p != "[unk]" for w in p.split() if w not in vocab}
        )
        check(
            "all words in vocabulary",
            not missing,
            f"missing: {missing}" if missing else "",
        )

    print()
    print("ALL GOOD" if not fails else f"{fails} CHECK(S) FAILED")


def log_mic_level(stop):
    while not stop.is_set():
        time.sleep(0.5)
        if METER.ready:
            log.info("Mic level %.1f dBFS", METER.level)


def run_test(name, dry_run, backend, tts, no_arm=False):
    if name == "match":
        run_self_check()
        return

    # |     if name == "sfx":
    # |         fx = SoundFX()
    # |         for s in ("laugh", "applause", "rimshot", "jingle"):
    # |             fx.play(s)
    # |             time.sleep(0.6)
    # |         return

    if name == "mic":
        stop = threading.Event()
        threading.Thread(target=log_mic_level, args=(stop,), daemon=True).start()
        try:
            listen_loop(
                lambda i: log.info("INTENT -> %s", i),
                lambda: False,
                threading.Event(),
                stop,
            )
        except KeyboardInterrupt:
            pass
        return

    if name in ("wave", "gesture"):
        arm = None if no_arm else make_arm(dry_run, backend)
        if not arm:
            return
        try:
            arm.go_rest()
            if name == "wave":
                arm.wave()
            else:
                arm.nod()
                time.sleep(0.8)
                arm.shake()
                time.sleep(0.8)
                # |                 arm.sway(cycles=2)
                # |                 time.sleep(0.8)
                arm.wave()
            arm.go_off()
        finally:
            arm.close()
        return

    # |     if name in ("crowd", "simon"):
    # |         arm = make_arm(dry_run, backend)
    # |         buddy = Buddy(arm, Voice(tts), None, SoundFX())
    # |         stop = threading.Event()
    # |         threading.Thread(target=run_listener, args=(buddy, stop), daemon=True).start()
    # |         keys = threading.Thread(target=key_loop, args=(buddy, stop), daemon=True)
    # |         keys.start()  # keyboard answers work in the test too
    # |         log.info("Waiting for the microphone...")
    # |         for _ in range(100):
    # |             if METER.ready:
    # |                 break
    # |             time.sleep(0.2)
    # |         try:
    # |             if arm:
    # |                 arm.go_rest()
    # |             buddy.do(name)
    # |             if arm:
    # |                 arm.go_off()
    # |         finally:
    # |             stop.set()
    # |             keys.join(timeout=1.5)  # lets the terminal go back to normal
    # |             if arm:
    # |                 arm.close()
    # |         return

    voice = Voice(tts)
    # |     fx = SoundFX()
    if name == "tts":
        voice.say(
            "Hello! I am JetArm. This is a speaker test. Can you hear me clearly?"
        )
    # |     elif name == "joke":
    # |         book = JokeBook(JOKES_FILE)
    # |         time.sleep(3.5)  # give the online fetch a moment
    # |         buddy = Buddy(None, voice, book, fx)
    # |         for _ in range(3):
    # |             buddy._tell_joke()
    # |             time.sleep(1.0)
    elif name == "time":
        now = get_now()
        actual = period_for(now.hour)
        log.info(
            "System clock: %s | Buddy clock (India time): %s -> period: %s",
            datetime.now().strftime("%H:%M"),
            now.strftime("%Y-%m-%d %H:%M"),
            actual,
        )
        for said in ("morning", "afternoon", "evening", "night"):
            log.info(
                "  say 'good %s' -> %s",
                said,
                (
                    "OK (matches the clock)"
                    if said == actual
                    else f"CORRECTION, it is {actual}"
                ),
            )
        buddy = Buddy(None, voice)
        buddy.awake.set()  # a sleeping buddy would ignore everything
        # |         buddy.do("time")
        # |         time.sleep(1)
        buddy.do("greet")
        time.sleep(1)
        wrong = "afternoon" if actual != "afternoon" else "morning"
        log.info("Now a deliberately WRONG greeting: good %s", wrong)
        buddy.do(wrong)
    elif name == "intents":
        arm = None if no_arm else make_arm(dry_run, backend)
        buddy = Buddy(arm, voice)
        try:
            time.sleep(3.5)  # the arm stays asleep until the "wake" step below
            for intent in ALL_INTENTS:
                log.info("=============== %s ===============", intent)
                buddy.do(intent)
                time.sleep(1.0)
            if arm:
                arm.go_off()
        finally:
            if arm:
                arm.close()


def main():
    ap = argparse.ArgumentParser(description="JetArm Buddy - greeter edition")
    ap.add_argument(
        "--content",
        default=DEFAULT_CONTENT,
        help="python file with INTENTS and POOLS (default: %(default)s)",
    )
    ap.add_argument(
        "--test",
        choices=["match", "tts", "time", "mic", "wave", "gesture", "intents"],
        help="test one part",
    )
    # |     ap.add_argument("--test", choices=["match", "tts", "sfx", "joke", "time", "mic",
    # |                                        "wave", "gesture", "crowd", "simon", "intents"], help="test one module")
    ap.add_argument(
        "--live", action="store_true", help="really move the arm (default: dry run)"
    )
    ap.add_argument(
        "--no-arm",
        action="store_true",
        help="never create or move the arm; voice and mic still run",
    )
    ap.add_argument(
        "--backend",
        choices=["cli", "rclpy"],
        default=ARM_BACKEND,
        help="how to send servo commands (default: %(default)s)",
    )
    ap.add_argument(
        "--tts",
        choices=["kokoro", "espeak"],
        default=TTS_ENGINE,
        help="text-to-speech engine (default: %(default)s)",
    )
    ap.add_argument(
        "--time",
        metavar="HH:MM",
        help="pretend it is this time of day (to test clock-aware greetings)",
    )
    ap.add_argument(
        "--verbose", action="store_true", help="show step-by-step publish logs"
    )
    ap.add_argument(
        "--camera",
        default=CAMERA,
        help="camera for 'hi jet arm': 0 = USB webcam; ros:/topic on the JetArm (default: %(default)s)",
    )
    ap.add_argument(
        "--screen",
        action="store_true",
        help="serve the tambola big screen page on port %d" % TAMBOLA_PORT,
    )
    args = ap.parse_args()
    load_content(args.content)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.time:
        set_fake_time(args.time)
        log.info("Pretend clock: it is now %s", get_now().strftime("%H:%M"))
    dry_run = not args.live
    log.info(
        "Mode: %s, backend: %s, tts: %s",
        (
            "NO ARM (voice and mic only)"
            if args.no_arm
            else ("DRY RUN (arm will not move)" if dry_run else "LIVE (arm WILL move)")
        ),
        args.backend,
        args.tts,
    )

    if args.test:
        run_test(args.test, dry_run, args.backend, args.tts, args.no_arm)
        return

    arm = None if args.no_arm else make_arm(dry_run, args.backend)
    voice = Voice(args.tts)
    buddy = Buddy(arm, voice, camera=args.camera)
    stop = threading.Event()
    server = start_tambola_web(buddy) if args.screen else None
    try:
        if START_AWAKE:
            buddy.awake.set()
            if arm:
                arm.go_rest()
            voice.say(READY_LINE)
        else:
            log.info("ASLEEP - say 'hey jet arm' (or press u) to wake me up")
        if KOKORO_PRECACHE:
            voice.prewarm(fixed_phrases() + tambola_phrases())
        threading.Thread(target=run_listener, args=(buddy, stop), daemon=True).start()
        key_loop(buddy, stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if server:
            server.shutdown()
        if (
            buddy.awake.is_set()
        ):  # a sleeping arm is already folded down: nothing to say or move
            power_down(arm, voice)
        if arm:
            arm.close()


if __name__ == "__main__":
    main()
