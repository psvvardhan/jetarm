#!/usr/bin/env python3
"""
JetArm Buddy - STEP 1: listen -> speak back -> wave -> tell jokes.

Hardware: Hiwonder JetArm (ROS2 image) on Jetson Orin Nano, USB mic + speaker.

One-time setup (do it while you have internet):
    sudo apt install espeak-ng libportaudio2
    pip3 install vosk sounddevice pyjokes
    pip3 install kokoro soundfile      # nicer voice; if missing, espeak-ng is used
    # Run '--test tts' ONCE while online: Kokoro downloads its model + voice to the
    # HuggingFace cache. After that you can run offline (export HF_HUB_OFFLINE=1).
    # unzip vosk-model-small-en-us-0.15 and set MODEL_PATH below

Test each module on its own (in this order):
    python3 jetarm_buddy.py --test tts      # 1. does the speaker talk?
    python3 jetarm_buddy.py --test joke     # 2. jokes (online + saved + pyjokes)
    python3 jetarm_buddy.py --test mic      # 3. does the mic hear "hi", "good morning"?
    python3 jetarm_buddy.py --test wave     # 4. arm wave only (dry run unless --live)
    python3 jetarm_buddy.py                 # 5. everything together (dry run)
    python3 jetarm_buddy.py --live          # 6. everything, arm really moves

Choose the voice engine with --tts (default is TTS_ENGINE below):
    python3 jetarm_buddy.py --test tts --tts espeak    # robotic espeak-ng voice only
    python3 jetarm_buddy.py --test tts --tts kokoro    # Kokoro (falls back to espeak-ng on errors)
    python3 jetarm_buddy.py --live --tts espeak        # full run using espeak-ng

Person following (camera; needs person_follow.py next to this file):
    sudo systemctl stop start_app_node.service            # once per boot
    ros2 launch sdk jetarm_sdk.launch.py                  # terminal 1
    python3 jetarm_buddy.py --live --follow --launch-camera --show --detector hog   # terminal 2
    (--launch-camera starts/stops the camera driver for you; --show opens the camera
     window on the robot's screen; drop --detector hog to use YOLO if it is installed)
    Keys:  s save the person in view | f follow on/off | x forget the saved person
    Voice: "remember me" | "follow me" | "stop following"
    The base measures its turn direction by itself at start (--pan-sign 1/-1 to force it).
    Test the camera + detection alone first (no arm):
        python3 person_follow.py --launch-camera --detector hog --show --enroll

For tests 4-6 on the arm:
    sudo systemctl stop start_app_node.service      # stop the stock auto-start app
    ros2 launch sdk jetarm_sdk.launch.py             # terminal 1: hardware SDK
    python3 jetarm_buddy.py ...                      # terminal 2: this script

Keyboard (works in the terminal, no Enter needed) - your reliable backup when the
room is noisy:
    h hello+wave   m good morning+wave   a afternoon   e evening
    j joke         y "how are you"       n name        t thanks
    b goodbye+wave q quit

List audio devices with:  python3 -m sounddevice
"""

import argparse
import collections
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import queue
from pathlib import Path

if os.name != "nt":  # terminal key handling is POSIX-only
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
MIC_DEVICE = (
    None if os.name == "nt" else 26
)  # None = system default; or an index/name from `python3 -m sounddevice`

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
TTS_PRONUNCIATION = {"JetArm": "Jet Arm"}  # spoken spelling fixes (both engines)
READY_LINE = "Hello! I am JetArm, ready to greet you."

# espeak-ng voice: -s speed (words/min), -p pitch 0-99, -a volume 0-200
TTS_VOICE = "en-us"
TTS_SPEED = 150
TTS_PITCH = 75
TTS_VOLUME = 120

# Jokes
DATA_DIR = Path(__file__).resolve().parent / "data"
JOKES_FILE = DATA_DIR / "jokes.txt"  # one joke per line, "setup | punchline"
ONLINE_JOKES = True  # fetch a fresh joke in the background when wifi works
ONLINE_JOKE_URL = "https://icanhazdadjoke.com/"

# ------------------------------------------------------------------------

log = logging.getLogger("buddy")

# What the mic listens for. First matching intent wins, so keep specific ones first.
INTENTS = [
    ("morning", ["good morning"]),
    ("afternoon", ["good afternoon"]),
    ("evening", ["good evening"]),
    ("how_are_you", ["how are you"]),
    ("name", ["what is your name"]),
    ("joke", ["tell me a joke", "joke"]),
    ("thanks", ["thank you", "thanks"]),
    ("bye", ["goodbye", "bye"]),
    ("remember", ["remember me"]),
    ("follow", ["follow me"]),
    ("stop_follow", ["stop following"]),
    ("hello", ["hello", "hi", "hey"]),
]
GRAMMAR = [p for _, phrases in INTENTS for p in phrases] + ["[unk]"]
WAVE_INTENTS = {"hello", "morning", "afternoon", "evening", "bye"}
FOLLOW_INTENTS = {"remember", "follow", "stop_follow"}

REPLIES = {
    "hello": [
        "Hello! Welcome to our stall. I am JetArm, a robotic arm. It is a pleasure to meet you.",
        "Hi there! Welcome. I am JetArm, and I am happy to see you today.",
        "Hello and welcome! Thank you for stopping by.",
    ],
    "morning": [
        "Good morning! Welcome to the community roadshow. I hope you have a wonderful day.",
        "Good morning, and welcome! It is great to see you.",
    ],
    "afternoon": [
        "Good afternoon! Welcome to the community roadshow. Thank you for visiting.",
        "Good afternoon, and welcome! I hope you are enjoying the event.",
    ],
    "evening": [
        "Good evening! Welcome, and thank you for joining us.",
    ],
    "how_are_you": [
        "I am running at full power, thank you for asking. How are you today?",
    ],
    "name": [
        "My name is JetArm. I am a robotic arm, powered by a Jetson Orin Nano.",
    ],
    "thanks": [
        "You are most welcome!",
        "My pleasure. Happy to help.",
    ],
    "bye": [
        "Goodbye! Thank you for visiting. Have a great day.",
        "Thank you for stopping by. See you again soon!",
    ],
}
# Spoken (sadly) while the arm goes to OFF_POSE when the script stops.
SAD_GOODBYES = [
    "Oh no... it is time for me to go to sleep. Thank you for being with me today. "
    "I will miss you all. Goodbye, my friends.",
    "My battery is fading... and my arm is growing tired. It was wonderful meeting you. "
    "Please do not forget me. Goodbye.",
    "Powering down now... It will be so quiet and lonely in the dark. "
    "Thank you for everything. Goodbye.",
]
JOKE_INTROS = [
    "Here is one for you.",
    "Okay, get ready.",
    "Let me think of a good one.",
]
JOKE_REACTIONS = [
    "Ha ha ha.",
    "Thank you, I will be here all day.",
    "I have more, just ask.",
]

# Seeded into data/jokes.txt the first time. Edit that file to add your own.
BUILTIN_JOKES = [
    "Why do programmers prefer dark mode? | Because light attracts bugs.",
    "Why did the developer go broke? | Because he used up all his cache.",
    "How many programmers does it take to change a light bulb? | None. That is a hardware problem.",
    "Why do Java developers wear glasses? | Because they do not see sharp.",
    "There are only 10 kinds of people in the world. | Those who understand binary, and those who do not.",
    "A SQL query walks into a bar, walks up to two tables and asks | Can I join you?",
    "Why was the robot never afraid? | Because it had nerves of steel.",
    "What is a robot's favourite snack? | Microchips.",
    "Why did the robot arm get promoted? | Because it always knew how to handle things.",
    "I would tell you a UDP joke | but you might not get it.",
]


# ------------------------------- speech out -------------------------------


class Voice:
    """Text to speech. Engine is "kokoro" or "espeak".

    "kokoro": Kokoro first; espeak-ng if Kokoro is missing or fails.
    "espeak": espeak-ng only (Kokoro is never loaded).
    """

    MAX_CACHE = 150

    def __init__(self, engine=TTS_ENGINE):
        self.engine = engine
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        self.kokoro = None
        self.cache = {}  # text -> float32 audio
        self.fail_count = 0
        self.gen_lock = threading.Lock()  # one Kokoro generation at a time
        if engine == "kokoro":
            try:
                from kokoro import KPipeline

                log.info("Loading Kokoro voice...")
                self.kokoro = KPipeline(lang_code=KOKORO_LANG)
            except Exception as e:
                log.warning("Kokoro not available (%s) - using espeak-ng", e)
        else:
            log.info("Using espeak-ng voice (Kokoro disabled)")
        if not self.kokoro and not self.exe and os.name != "nt":
            log.warning(
                "No voice engine found (sudo apt install espeak-ng). Speech will only be printed."
            )

    # ---- Kokoro ----
    def _synth(self, text):
        import numpy as np

        spoken = text
        for k, v in TTS_PRONUNCIATION.items():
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
        import numpy as np
        import sounddevice as sd

        audio = self.cache.get(text)
        if audio is None:
            audio = self._synth(text)
            if len(self.cache) < self.MAX_CACHE:
                self.cache[text] = audio
        # Some Windows outputs reject 24 kHz, so play at the device's own rate.
        rate = int(sd.query_devices(SPEAKER_DEVICE, "output")["default_samplerate"])
        if rate != KOKORO_RATE:
            n = int(len(audio) * rate / KOKORO_RATE)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio
            ).astype("float32")
        for attempt in (1, 2):
            try:
                sd.play(audio, samplerate=rate, device=SPEAKER_DEVICE)
                sd.wait()  # block until finished
                return
            except sd.PortAudioError:
                if attempt == 2:
                    raise
                time.sleep(0.3)  # MME sometimes fails to open the stream once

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

    # ---- Windows built-in voice (SAPI, no install needed) ----
    def _say_sapi(self, text):
        # Text goes via an environment variable so quotes in speech cannot break the command.
        cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($env:JETARM_SAY)"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            env=dict(os.environ, JETARM_SAY=text),
            check=False,
        )

    # ---- espeak-ng ----
    def _say_espeak(self, text):
        spoken = text
        for k, v in TTS_PRONUNCIATION.items():
            spoken = spoken.replace(k, v)
        if not self.exe:
            if os.name == "nt":
                self._say_sapi(spoken)
            else:
                time.sleep(min(4.0, len(text) / 15))
            return
        r = subprocess.run(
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
            check=False,
        )
        if r.stderr.strip():
            log.debug("espeak stderr: %s", r.stderr.strip())

    def say(self, text):
        log.info("SAY: %s", text)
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


def fixed_phrases():
    """Every line the buddy says that does not change, for pre-caching."""
    out = [READY_LINE]
    for lines in REPLIES.values():
        out += lines
    out += JOKE_INTROS + JOKE_REACTIONS + SAD_GOODBYES
    for j in BUILTIN_JOKES:
        out += [x for x in split_joke(j) if x]
    return out


# --------------------------------- jokes ---------------------------------


def split_joke(joke):
    """Return (setup, punchline or None)."""
    if "|" in joke:
        a, b = joke.split("|", 1)
        return a.strip(), b.strip()
    i = joke.find("?")
    if 0 < i < len(joke) - 1:
        return joke[: i + 1].strip(), joke[i + 1 :].strip()
    return joke.strip(), None


class JokeBook:
    """Fresh online joke when possible, otherwise saved file + pyjokes. Online jokes are saved."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.prefetched = None
        self.recent = collections.deque(maxlen=6)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            header = "# One joke per line. Use 'setup | punchline'. Add your own!\n"
            path.write_text(header + "\n".join(BUILTIN_JOKES) + "\n", encoding="utf-8")
        if ONLINE_JOKES:
            self.prefetch()

    def prefetch(self):
        threading.Thread(target=self._fetch, daemon=True).start()

    def _fetch(self):
        try:
            req = urllib.request.Request(
                ONLINE_JOKE_URL,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "JetArm roadshow demo",
                },
            )
            with urllib.request.urlopen(req, timeout=3) as r:
                joke = " ".join(json.load(r).get("joke", "").split())
        except Exception as e:  # no wifi, timeout, blocked...
            log.info("Online joke not available (%s) - using saved jokes", e)
            return
        if joke:
            with self.lock:
                self.prefetched = joke

    def _saved(self):
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]

    def _save(self, joke):
        if joke.lower() in (j.lower() for j in self._saved()):
            return
        with self.path.open("a", encoding="utf-8") as f:
            f.write(joke + "\n")
        log.info("Saved new joke to %s", self.path)

    def get(self):
        with self.lock:
            joke, self.prefetched = self.prefetched, None
        if joke:
            self._save(joke)
            if ONLINE_JOKES:
                self.prefetch()
        else:
            pool = self._saved()
            try:
                import pyjokes

                pool += [pyjokes.get_joke() for _ in range(3)]
            except Exception:
                pass
            fresh = [j for j in pool if j not in self.recent] or pool
            joke = random.choice(fresh)
        self.recent.append(joke)
        return split_joke(joke)


# ----------------------------------- arm -----------------------------------


class Arm:
    """Moves the servos. In dry-run mode it only logs.

    backend "rclpy" : publishes directly from Python (fast, default).
    backend "cli"   : sends each move with `ros2 topic pub` (no rclpy in this process).
                      Slower per move (~1 s); a fallback in case rclpy misbehaves.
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

    def send(self, pose, duration):
        """Publish a move and return at once (live following; move() would block)."""
        if self.dry_run:
            log.debug("[dry run] send %s over %.2fs", pose, duration)
            return
        if self.backend != "rclpy":
            raise RuntimeError(
                "Following needs --backend rclpy (the cli backend is too slow)"
            )
        msg = self._ServosPosition()
        msg.duration = float(duration)
        msg.position = [
            self._ServoPosition(id=i, position=int(p)) for i, p in pose.items()
        ]
        self.pub.publish(msg)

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


# --------------------------------- behaviour ---------------------------------


class Buddy:
    """Turns an intent (hello, joke, ...) into speech + arm motion. One action at a time."""

    def __init__(self, arm, voice, jokes):
        self.arm, self.voice, self.jokes = arm, voice, jokes
        self.lock = threading.Lock()
        self.busy = threading.Event()  # set while talking/waving (mic is ignored)
        self.reset_needed = threading.Event()  # tells the mic loop to flush its buffers
        self.moving = (
            threading.Event()
        )  # set while a wave owns the arm (follower pauses)
        self.follower = None  # person_follow.Follower, set in main() if --follow
        self.mute_until = 0.0

    def mic_blocked(self):
        return self.busy.is_set() or time.monotonic() < self.mute_until

    def do(self, intent):
        if not self.lock.acquire(blocking=False):
            log.info("Busy - ignoring '%s'", intent)
            return
        self.busy.set()
        try:
            log.info("Action: %s", intent)
            if intent == "joke":
                self._tell_joke()
            elif intent in FOLLOW_INTENTS:
                self._follow_command(intent)
            else:
                self._speak_and_wave(
                    random.choice(REPLIES[intent]), wave=intent in WAVE_INTENTS
                )
        except Exception:
            log.exception("Action failed")
        finally:
            self.mute_until = time.monotonic() + 0.8  # let the room echo die down
            self.busy.clear()
            self.reset_needed.set()
            self.lock.release()

    def _wave(self):
        if self.arm:
            self.moving.set()
            try:
                self.arm.wave()
            finally:
                self.moving.clear()
        else:
            log.info("[no arm] would wave")
            time.sleep(5)

    def _speak_and_wave(self, text, wave=True):
        t = threading.Thread(target=self.voice.say, args=(text,))
        t.start()
        if wave:
            self._wave()
        t.join()

    def _follow_command(self, intent):
        f = self.follower
        if not f:
            self.voice.say("My follow mode is not switched on.")
        elif intent == "remember":
            self.voice.say(
                "Okay. Please stand in front of me and stay still for a moment."
            )
            f.request_enroll()
        elif intent == "follow":
            if f.set_following(True):
                self.voice.say("Okay, I will follow you.")
            else:
                self.voice.say(
                    "I do not know who to follow yet. Say remember me first."
                )
        else:
            f.set_following(False)
            self.voice.say("Okay, I will stop following.")

    def announce(self, text):
        """Say a one-off line with the mic muted. Skipped if another action is running."""
        if not self.lock.acquire(blocking=False):
            return
        self.busy.set()
        try:
            self.voice.say(text)
        except Exception:
            log.exception("announce failed")
        finally:
            self.mute_until = time.monotonic() + 0.8
            self.busy.clear()
            self.reset_needed.set()
            self.lock.release()

    def on_follow_event(self, event):
        lines = {
            "enrolled": "Got it. I will remember you, and I will follow you.",
            "enroll_failed": "Sorry, I could not see you clearly. Please stand in front of me and try again.",
        }
        text = lines.get(event)
        if text:
            threading.Thread(target=self.announce, args=(text,), daemon=True).start()

    def _tell_joke(self):
        self.voice.say(random.choice(JOKE_INTROS))
        setup, punch = self.jokes.get()
        self.voice.say(setup)
        if punch:
            time.sleep(1.2)  # comedic pause
            self.voice.say(punch)
        time.sleep(0.4)
        self.voice.say(random.choice(JOKE_REACTIONS))


def power_down(arm, voice):
    """Say a sad goodbye while the arm sinks to OFF_POSE."""
    talk = threading.Thread(target=voice.say, args=(random.choice(SAD_GOODBYES),))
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
    from vosk import KaldiRecognizer, Model, SetLogLevel

    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    rec = KaldiRecognizer(model, SAMPLE_RATE, json.dumps(GRAMMAR))
    audio_q = queue.Queue()

    def on_audio(indata, frames, time_info, status):
        if not blocked():  # ignore our own voice and servo noise
            audio_q.put(bytes(indata))

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=4000,
        device=MIC_DEVICE,
        dtype="int16",
        channels=1,
        callback=on_audio,
    ):
        log.info("Listening... say: hi / hello / good morning / tell me a joke / bye")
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
                intent = match_intent(text)
                log.info("Heard: %r -> %s", text, intent)
                if intent:
                    threading.Thread(
                        target=on_intent, args=(intent,), daemon=True
                    ).start()


def run_listener(*args):
    stop = args[-1]
    try:
        listen_loop(*args)
    except Exception:
        log.exception(
            "Mic listener stopped (check MODEL_PATH / MIC_DEVICE). Keyboard still works."
        )


# ------------------------------- keyboard -------------------------------

KEYMAP = {
    "h": "hello",
    "m": "morning",
    "a": "afternoon",
    "e": "evening",
    "j": "joke",
    "y": "how_are_you",
    "n": "name",
    "t": "thanks",
    "b": "bye",
}
HELP = (
    "Keys: h hello | m morning | a afternoon | e evening | j joke | "
    "y how are you | n name | t thanks | b bye | q quit"
)


def key_loop(buddy, stop, extra=None):
    extra = extra or {}
    if not sys.stdin.isatty():
        stop.wait()
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # single keypresses, Ctrl-C still works
        print(HELP)
        if extra:
            print("Follow keys: s save person | f follow on/off | x forget person")
        while not stop.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            ch = sys.stdin.read(1).lower()
            if ch == "q":
                stop.set()
            elif ch in KEYMAP:
                threading.Thread(
                    target=buddy.do, args=(KEYMAP[ch],), daemon=True
                ).start()
            elif ch in extra:
                threading.Thread(target=extra[ch], daemon=True).start()
            elif ch == "?":
                print(HELP)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ----------------------------------- main -----------------------------------


def run_test(name, dry_run, backend, tts):
    voice = Voice(tts)
    if name == "tts":
        voice.say(
            "Hello! I am JetArm. This is a speaker test. Can you hear me clearly?"
        )
    elif name == "joke":
        book = JokeBook(JOKES_FILE)
        time.sleep(3.5)  # give the online fetch a moment
        for _ in range(3):
            setup, punch = book.get()
            voice.say(setup)
            if punch:
                time.sleep(1.0)
                voice.say(punch)
    elif name == "mic":
        stop = threading.Event()
        try:
            listen_loop(
                lambda i: log.info("INTENT -> %s", i),
                lambda: False,
                threading.Event(),
                stop,
            )
        except KeyboardInterrupt:
            pass
    elif name == "wave":
        arm = Arm(dry_run, backend)
        try:
            arm.go_rest()
            arm.wave()
            arm.go_off()
        finally:
            arm.close()


def main():
    ap = argparse.ArgumentParser(description="JetArm Buddy - step 1")
    ap.add_argument(
        "--test", choices=["tts", "joke", "mic", "wave"], help="test one module"
    )
    ap.add_argument(
        "--live", action="store_true", help="really move the arm (default: dry run)"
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
        "--follow",
        action="store_true",
        help="camera: detect, remember and follow a person (needs person_follow.py)",
    )
    ap.add_argument(
        "--camera",
        default="ros:/depth_cam/rgb/image_raw",
        help='ROS topic as "ros:/topic" (JetArm camera), or a USB index / device '
        "path (default: %(default)s)",
    )
    ap.add_argument(
        "--launch-camera",
        action="store_true",
        help="start the camera driver (ros2 launch peripherals depth_camera.launch.py) "
        "and stop it at exit",
    )
    ap.add_argument(
        "--show",
        action="store_true",
        help="--follow: show the camera window on the robot's screen (q quits)",
    )
    ap.add_argument(
        "--pan-sign",
        default="auto",
        choices=["auto", "1", "-1"],
        help="--follow: which way the base turns towards the person; "
        "auto = measure it at start (default: %(default)s)",
    )
    ap.add_argument(
        "--detector",
        choices=["yolo", "hog"],
        default="yolo",
        help="person detector for --follow (default: %(default)s)",
    )
    ap.add_argument(
        "--verbose", action="store_true", help="show step-by-step publish logs"
    )
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    dry_run = not args.live
    log.info(
        "Mode: %s, backend: %s, tts: %s",
        "DRY RUN (arm will not move)" if dry_run else "LIVE (arm WILL move)",
        args.backend,
        args.tts,
    )

    if args.test:
        run_test(args.test, dry_run, args.backend, args.tts)
        return

    arm = None
    try:
        arm = Arm(dry_run, args.backend)
    except ImportError as e:
        if not dry_run:
            raise
        log.warning("ROS2 not available (%s) - running without an arm", e)

    voice = Voice(args.tts)
    buddy = Buddy(arm, voice, JokeBook(JOKES_FILE))
    stop = threading.Event()

    follower = None
    driver = None
    if args.follow:
        try:
            import person_follow

            if args.launch_camera:
                driver = person_follow.CameraDriver()
            if args.show and "DISPLAY" not in os.environ:
                os.environ["DISPLAY"] = ":0"  # the robot's own screen
            follower = person_follow.Follower(
                arm,
                person_follow.make_detector(args.detector),
                args.camera,
                home_pan=REST_POSE[1],
                stop=stop,
                paused=buddy.moving.is_set,
                on_event=buddy.on_follow_event,
                show=args.show,
                pan_sign=args.pan_sign,
                camera_wait=person_follow.DRIVER_START_WAIT if driver else 8.0,
            )
            buddy.follower = follower
        except Exception:
            log.exception("Person following is disabled")
            if driver:
                driver.stop()
                driver = None
    elif args.launch_camera:
        log.warning("--launch-camera only does something together with --follow")

    try:
        if arm:
            arm.go_rest()
        voice.say(READY_LINE)
        if follower:
            follower.start()
        if KOKORO_PRECACHE:
            voice.prewarm(fixed_phrases())
        threading.Thread(
            target=run_listener,
            args=(buddy.do, buddy.mic_blocked, buddy.reset_needed, stop),
            daemon=True,
        ).start()
        extra = None
        if follower:
            extra = {
                "s": follower.request_enroll,
                "f": follower.toggle_following,
                "x": follower.forget,
            }
        key_loop(buddy, stop, extra)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if follower:
            follower.join()  # stop sending servo commands before the power-down move
        try:
            power_down(arm, voice)
        finally:
            if arm:
                arm.close()
            if driver:
                driver.stop()


if __name__ == "__main__":
    main()
