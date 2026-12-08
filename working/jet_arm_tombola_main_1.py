#!/usr/bin/env python3
"""
JetArm Tombola - MAIN FILE (voice + speaker + mic + arm + big screen, one program).

Keep these 2 files together in ONE folder, then run this file:
    jet_arm_tombola_main.py   (this file)
    jet_arm_tambola_1.html      (the big screen page)

Dry run (arm does not move):   python3 jet_arm_tombola_main.py
Live arm (SDK running):        python3 jet_arm_tombola_main.py --live
Big screen:                    http://localhost:8000   (or http://<jetson-ip>:8000)
"""

import argparse
import json
import logging
import os
import queue
import random
import select
import shutil
import subprocess
import sys
import termios
import threading
import time
import tty
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import numpy as np

# ============================== CONFIG ==============================
MODEL_PATH = os.environ.get("JETARM_VOSK_MODEL", "/home/ubuntu/aqu2kor/vosk-model-small-en-us-0.15")
MIC_RATE = int(os.environ.get("JETARM_MIC_RATE", "44100"))   # preferred mic rate (auto-fallback)
VOSK_RATE = 16000                                            # Vosk needs 16 kHz (we resample)
MIC_DEVICE = int(os.environ["JETARM_MIC_DEVICE"]) if os.environ.get("JETARM_MIC_DEVICE", "").isdigit() else None
SPEAKER_DEVICE = None                                        # None = auto (sysdefault)
PORT = int(os.environ.get("TOMBOLA_PORT", "8000"))
HERE = Path(__file__).resolve().parent
HTML_FILE = next((p for p in (HERE / "jet_arm_tambola_1.html", HERE / "jet_arm_tambola_1.html")
                  if p.exists()), HERE / "jet_arm_tambola_1.html")
SERVO_TOPIC = "/ros_robot_controller/bus_servo/set_position"

MAX_NUMBER = 90
PAUSE_EVERY = 15                       # event break after every 15 numbers
SAY_ORDER = "number_first"             # "number_first" = "Number 32. Buckle my shoe."
                                       # "phrase_first" = "Buckle my shoe. Number 32."
PAUSE_TEXT = "Pause! Event time. Please enjoy the event. Say resume when we continue the tombola."
RESUME_TEXT = "Welcome back! Let us continue the tombola."
WINNER_TEXT = "Congratulations to the winner! Let us all clap for you!"
PAUSE_TEXT_FIRST = "Pause for the event. Say resume when you are ready."

# Gripper and wrist only (servo 5 = wrist, servo 10 = gripper). Tune these on your arm.
REST_POSE = {1: 500, 2: 550, 3: 225, 4: 400, 5: 500, 10: 600}
OFF_POSE = {1: 500, 2: 550, 3: 100, 4: 100, 5: 500, 10: 600}
PICK_POSE = {5: 455, 10: 470}          # small wrist dip + gripper closes on the ball
PICK_TIME = 0.35
CLAP_OPEN, CLAP_CLOSE = 620, 340       # gripper 10 for clapping
CLAP_TIMES = 5
ECHO_SECONDS = 1.5           # ignore the mic this long after the robot speaks
MIN_LEVEL = 120              # minimum loudness (RMS) that counts as speech; adapts to the room
MIN_WORD_CONF = 0.6          # Vosk confidence each word must reach (raise to 0.8 if noise triggers)
REPEAT_BLOCK_SECONDS = 3.0   # same command ignored for this long after it ran

LINGO = {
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

log = logging.getLogger("tombola")

VOICE_PHRASES = {
    "welcome": "welcome",
    "start tombola": "start",
    "next number": "next",
    "previous number": "previous",
    "repeat number": "repeat",
    "pause": "pause",
    "resume": "resume",
    "clap": "clap",
    "we have a winner": "winner",
    "stop tombola": "stop",
}
MIC_MUTED = threading.Event()   # set by m (mute) / i (unmute); reset is key R only
VOICE_GRAMMAR = list(VOICE_PHRASES) + ["[unk]"]
ALLOWED_CMDS = {"welcome", "start", "next", "previous", "repeat", "pause", "resume",
                "clap", "winner", "stop", "reset"}

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

log_fmt = "%(asctime)s %(message)s"


def say_number(n: int) -> str:
    if n < 20:
        return ONES[n]
    return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])


def call_sentence(n: int) -> str:
    num = f"Number {say_number(n)}."
    phrase = LINGO[n] + "."
    return f"{phrase} {num}" if SAY_ORDER == "phrase_first" else f"{num} {phrase}"


# ============================ AUDIO (speaker) ============================

def find_working_speaker_device():
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        for i, d in enumerate(devices):
            if d.get("max_output_channels", 0) > 0 and "sysdefault" in d["name"].lower():
                return i
        out = sd.default.device[1]
        if out is not None and out >= 0 and sd.query_devices(out).get("max_output_channels", 0) > 0:
            return out
        for i, d in enumerate(devices):
            if d.get("max_output_channels", 0) > 0 and "usb" in d["name"].lower():
                return i
    except Exception:
        pass
    return None


def play_audio(audio, sr: int):
    """Plays audio through ALSA sysdefault (the path that works on your board)."""
    import tempfile
    import wave
    if shutil.which("aplay"):
        pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype(np.int16)
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm.tobytes())
            subprocess.run(["aplay", "-q", "-D", "sysdefault", path], check=False)
        finally:
            os.remove(path)
        return
    import sounddevice as sd
    sd.play(audio, samplerate=sr, device=speaker_device())
    sd.wait()


def speaker_device():
    return SPEAKER_DEVICE if SPEAKER_DEVICE is not None else find_working_speaker_device()


def make_applause():
    rng = np.random.default_rng(11)
    sr, dur = 22050, 2.6
    n = int(dur * sr)
    out = np.zeros(n)
    for tt in rng.beta(2.0, 3.0, size=300) * dur * 0.95:
        s = int(tt * sr)
        length = min(int(rng.uniform(0.012, 0.035) * sr), n - s)
        if length > 0:
            out[s:s + length] += rng.standard_normal(length) * np.exp(-np.arange(length) / (length / 4))
    t = np.arange(n) / sr
    out += rng.standard_normal(n) * 0.10 * np.clip((dur - t) / 0.8, 0, 1)
    out = np.convolve(out, np.ones(3) / 3, mode="same")
    return (out / (np.max(np.abs(out)) + 1e-9) * 0.85).astype("float32"), sr


def make_fanfare():
    sr, parts = 22050, []
    for freq, dur in [(523.25, 0.14), (659.25, 0.14), (783.99, 0.14), (1046.5, 0.45)]:
        t = np.arange(int(dur * sr)) / sr
        tone = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
        parts.append(tone * np.minimum(1, t / 0.005) * np.exp(-t / (dur * 0.8)))
    a = np.concatenate(parts)
    return (a / (np.max(np.abs(a)) + 1e-9) * 0.8).astype("float32"), sr


class SoundFX:
    def __init__(self):
        self.cache = {}

    def play(self, name: str):
        try:
            if name not in self.cache:
                self.cache[name] = make_applause() if name == "applause" else make_fanfare()
            audio, sr = self.cache[name]
            play_audio(audio, sr)
        except Exception as e:
            log.warning("Sound '%s' failed (%s)", name, e)


class Voice:
    """Kokoro first (nicer), espeak-ng through aplay sysdefault as the fallback."""

    def __init__(self):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        self.kokoro = None
        self.cache = {}
        self.lock = threading.Lock()
        try:
            from kokoro import KPipeline
            self.kokoro = KPipeline(lang_code="a")
            log.info("Voice: Kokoro")
        except Exception as e:
            log.warning("Kokoro not available (%s) - using espeak-ng", e)

    def _synth(self, text):
        with self.lock:
            chunks = []
            for _, _, audio in self.kokoro(text, voice="af_heart", speed=1.0):
                if audio is not None:
                    if hasattr(audio, "detach"):
                        audio = audio.detach().cpu().numpy()
                    chunks.append(np.asarray(audio, dtype="float32"))
            return np.concatenate(chunks)

    def prewarm(self, texts):
        if not self.kokoro:
            return

        def run():
            for t in texts:
                if t not in self.cache:
                    try:
                        self.cache[t] = self._synth(t)
                    except Exception:
                        return
            log.info("Voice cache ready (%d phrases)", len(self.cache))
        threading.Thread(target=run, daemon=True).start()

    def say(self, text: str):
        log.info("SAY: %s", text)
        if self.kokoro:
            try:
                audio = self.cache.get(text)
                if audio is None:
                    audio = self._synth(text)
                    self.cache[text] = audio
                play_audio(audio, 24000)
                return
            except Exception as e:
                log.warning("Kokoro failed (%s) - espeak-ng for this line", e)
        if not self.exe:
            time.sleep(min(4.0, len(text) / 15))
            return
        if shutil.which("aplay"):
            espeak = subprocess.Popen([self.exe, "-v", "en-us", "-s", "150", "-p", "75",
                                       "-a", "120", "--stdout", text], stdout=subprocess.PIPE)
            player = subprocess.Popen(["aplay", "-q", "-D", "sysdefault"], stdin=espeak.stdout)
            espeak.stdout.close()
            player.wait()
            espeak.wait()
        else:
            subprocess.run([self.exe, "-v", "en-us", "-s", "150", "-p", "75", "-a", "120", text],
                           stderr=subprocess.DEVNULL, check=False)


# ============================== ARM ==============================

class Arm:
    """Publishes servo moves over ROS 2 (no spin thread, which caused the segfault)."""

    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        self.node = None
        if dry_run:
            return
        import rclpy
        from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
        self._rclpy, self._SP, self._SPs = rclpy, ServoPosition, ServosPosition
        rclpy.init()
        self.node = rclpy.create_node("jetarm_tombola")
        self.pub = self.node.create_publisher(ServosPosition, SERVO_TOPIC, 1)

    def move(self, pose, duration):
        if self.dry_run:
            log.info("[dry run] move %s over %.2fs", pose, duration)
            time.sleep(duration)
            return
        msg = self._SPs()
        msg.duration = float(duration)
        msg.position = [self._SP(id=i, position=int(p)) for i, p in pose.items()]
        self.pub.publish(msg)
        time.sleep(duration)

    def go_rest(self):
        self.move(REST_POSE, 1.5)

    def go_off(self):
        self.move(OFF_POSE, 1.5)

    def pick(self):
        """Same small movement for every number: wrist dips, gripper closes, then opens."""
        self.move(PICK_POSE, PICK_TIME)
        self.move(REST_POSE, PICK_TIME)

    def clap(self):
        """Gripper (10) claps while the wrist (5) stays upright."""
        for _ in range(CLAP_TIMES):
            self.move({5: 500, 10: CLAP_CLOSE}, 0.18)
            self.move({5: 500, 10: CLAP_OPEN}, 0.18)
        self.move(REST_POSE, 0.4)

    def close(self):
        if self.node:
            try:
                self.node.destroy_node()
                if self._rclpy.ok():
                    self._rclpy.shutdown()
            except Exception:
                pass
            self.node = None


# ============================== GAME ==============================

class Game:
    """The draw with pause events. Thread-safe."""

    def __init__(self):
        self.lock = threading.Lock()
        self.version = 0
        self.reset()

    def _bump(self):
        self.version += 1

    def reset(self):
        with self.lock:
            self.order = list(range(1, MAX_NUMBER + 1))
            random.shuffle(self.order)
            self.pos = -1
            self.called = []
            self.active = False
            self.paused = False
            self.winner = False
            self.completed = False
            self.since_pause = 0
            self._bump()

    def start(self) -> Optional[str]:
        with self.lock:
            if self.completed:
                return "The game is finished."
            if self.winner:
                return "We already have a winner."
            if self.active:
                return "The tombola is already running."
            self.active = True
            self._bump()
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
            if len(self.called) == MAX_NUMBER:
                self.completed = True
                self.active = False
            elif self.since_pause == PAUSE_EVERY:
                self.paused = True
                self.since_pause = 0
                event = True
            self._bump()
            return n, event

    def previous(self) -> Optional[int]:
        with self.lock:
            if self.pos <= 0:
                return None
            self.pos -= 1
            self._bump()
            return self.order[self.pos]

    def current(self) -> Optional[int]:
        with self.lock:
            return self.order[self.pos] if self.pos >= 0 else None

    def set(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)
            self._bump()

    def snapshot(self) -> dict:
        with self.lock:
            cur = self.order[self.pos] if self.pos >= 0 else None
            return {"active": self.active, "paused": self.paused, "winner": self.winner,
                    "completed": self.completed, "current": cur,
                    "phrase": LINGO.get(cur, "") if cur else "",
                    "called": list(self.called), "count": len(self.called),
                    "version": self.version,
                    "lingo": {str(k): v for k, v in LINGO.items()}}


# ============================ CONTROLLER ============================

class Controller:
    """One worker runs speech, arm and sound in order. Voice, keys and the web page
    only queue commands, so the mic never freezes while the robot works."""

    def __init__(self, game: Game, voice: Voice, arm: Arm):
        self.game, self.voice, self.arm = game, voice, arm
        self.fx = SoundFX()
        self.jobs = queue.Queue(maxsize=3)
        self.busy = threading.Event()
        self.mute_until = 0.0
        threading.Thread(target=self._worker, daemon=True).start()

    def blocked(self) -> bool:
        return self.busy.is_set() or time.monotonic() < self.mute_until

    def submit(self, cmd: str) -> bool:
        try:
            self.jobs.put_nowait(cmd)
            return True
        except queue.Full:
            log.info("Busy - '%s' skipped", cmd)
            return False

    def _worker(self):
        while True:
            cmd = self.jobs.get()
            self.busy.set()
            try:
                self._run(cmd)
            except Exception:
                log.exception("Command '%s' failed", cmd)
            finally:
                self.mute_until = time.monotonic() + ECHO_SECONDS
                self.busy.clear()

    def _together(self, text, action):
        t = threading.Thread(target=self.voice.say, args=(text,))
        t.start()
        try:
            action()
        finally:
            t.join()

    def _call(self, n, event):
        self._together(call_sentence(n), self.arm.pick)
        if event:
            self.voice.say(PAUSE_TEXT)

    def _run(self, cmd: str):
        log.info("Command: %s", cmd)
        if cmd == "welcome":
            self._together("Welcome to the JetArm tombola! Please get your sheets ready.", self.arm.clap)
        elif cmd == "start":
            err = self.game.start()
            if err:
                self.voice.say(err)
            else:
                self.voice.say("Let the tombola begin!")
                self._next()
        elif cmd == "next":
            err = self.game.can_call()
            if err:
                self.voice.say(err)
            else:
                self._next()
        elif cmd == "previous":
            n = self.game.previous()
            self.voice.say(f"The previous number was {say_number(n)}." if n else "There is no previous number.")
        elif cmd == "repeat":
            n = self.game.current()
            self.voice.say(call_sentence(n) if n else "No number has been called yet.")
        elif cmd == "pause":
            self.game.set(paused=True)
            self.voice.say(PAUSE_TEXT_FIRST)
        elif cmd == "resume":
            if self.game.winner or self.game.completed:
                self.voice.say("The game is over.")
            else:
                self.game.set(paused=False, active=True)
                self._together(RESUME_TEXT, self.arm.pick)
        elif cmd == "clap":
            self._together("Let us clap!", self.arm.clap)
            self.fx.play("applause")
        elif cmd == "winner":
            self.game.set(winner=True, active=False)
            self.fx.play("fanfare")
            self._together(WINNER_TEXT, self.arm.clap)
            self.fx.play("applause")
        elif cmd == "stop":
            self.game.set(active=False)
            self.voice.say("Tombola stopped. Thank you for playing.")
        elif cmd == "reset":
            self.game.reset()
            self.voice.say("New game. Say welcome to begin.")

    def _next(self):
        n, event = self.game.next()
        if self.game.snapshot()["completed"]:
            self._together("All ninety numbers are called. Game completed!", self.arm.clap)
            self.fx.play("applause")
            return
        self._call(n, event)


# ============================ MIC (voice) ============================

def find_working_mic_device():
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        for idx, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0 and ("xfm" in d["name"].lower() or "ring" in d["name"].lower()):
                return idx
        for idx, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0 and "sysdefault" in d["name"].lower():
                return idx
        def_in = sd.default.device[0]
        if def_in is not None and def_in >= 0 and sd.query_devices(def_in).get("max_input_channels", 0) > 0:
            return def_in
    except Exception:
        pass
    return None


def open_rate(device) -> int:
    """First rate the mic accepts (your USB mic rejected 16 kHz, so we fall back)."""
    import sounddevice as sd
    for r in dict.fromkeys([MIC_RATE, 44100, 48000, 16000]):
        try:
            sd.check_input_settings(device=device, samplerate=r, channels=1, dtype="int16")
            return r
        except Exception:
            continue
    return MIC_RATE


def to_vosk_rate(raw: bytes, rate: int) -> bytes:
    """Resample the mic's rate to the 16 kHz Vosk needs."""
    if rate == VOSK_RATE:
        return raw
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if len(x) == 0:
        return raw
    n_out = int(len(x) * VOSK_RATE / rate)
    y = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)
    return y.astype(np.int16).tobytes()


def match_command(text: str) -> Optional[str]:
    padded = f" {text} "
    for phrase, cmd in sorted(VOICE_PHRASES.items(), key=lambda x: -len(x[0])):
        if f" {phrase} " in padded:
            return cmd
    return None


def mic_loop(ctrl: Controller, stop: threading.Event):
    try:
        import sounddevice as sd
        from vosk import KaldiRecognizer, Model, SetLogLevel
        SetLogLevel(-1)
        model = Model(MODEL_PATH)
    except Exception as e:
        log.warning("Voice control off (%s). Keys and web buttons still work.", e)
        return
    rec = KaldiRecognizer(model, VOSK_RATE, json.dumps(VOICE_GRAMMAR))
    audio_q = queue.Queue()
    last_cmd = {}
    last = [time.monotonic()]

    level = {"floor": 0.0, "last_log": 0.0, "rate": MIC_RATE}

    def on_audio(indata, frames, t, status):
        last[0] = time.monotonic()
        raw = bytes(indata)
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
        # room noise floor follows quiet moments; speech must be clearly louder than it
        level["floor"] = rms if level["floor"] == 0 else 0.99 * level["floor"] + 0.01 * min(rms, level["floor"] * 1.2 + 1)
        gate = max(MIN_LEVEL, level["floor"] * 2.5)
        if time.monotonic() - level["last_log"] > 5:
            level["last_log"] = time.monotonic()
            log.info("Mic level %4d (speech needs above %d) muted=%s", rms, gate, MIC_MUTED.is_set())
        if MIC_MUTED.is_set() or ctrl.blocked():
            return
        if rms < gate:
            return
        audio_q.put(to_vosk_rate(raw, level["rate"]))

    while not stop.is_set():
        try:
            device = MIC_DEVICE if MIC_DEVICE is not None else find_working_mic_device()
            level["rate"] = open_rate(device)
            with sd.RawInputStream(samplerate=level["rate"], blocksize=2000, device=device,
                                   dtype="int16", channels=1, callback=on_audio):
                log.info("Mic open: [%s] %s at %d Hz", device, sd.query_devices(device)["name"], level["rate"])
                last[0] = time.monotonic()
                while not stop.is_set():
                    if time.monotonic() - last[0] > 5:
                        log.warning("No audio for 5 s - reopening mic")
                        break
                    try:
                        data = audio_q.get(timeout=0.3)
                    except queue.Empty:
                        continue
                    if rec.AcceptWaveform(data):
                        res = json.loads(rec.Result())
                        words = res.get("result", [])
                        text = res.get("text", "").strip()
                        if not text or text == "[unk]" or not words:
                            continue
                        if min(w.get("conf", 0) for w in words) < MIN_WORD_CONF:
                            log.info("Unsure, ignored: %r", text)
                            continue
                        cmd = match_command(text)
                        log.info("Heard: %r -> %s", text, cmd)
                        if cmd and MIC_MUTED.is_set() is False:
                            now = time.monotonic()
                            if now - last_cmd.get(cmd, 0) < REPEAT_BLOCK_SECONDS:
                                continue
                            last_cmd[cmd] = now
                            ctrl.submit(cmd)
        except Exception as e:
            log.warning("Mic error (%s) - retrying in 2 s", e)
            time.sleep(2)


# ============================ KEYS ============================

KEYS = {"w": "welcome", "s": "start", "n": "next", "p": "previous", "r": "repeat",
        "u": "pause", "e": "resume", "c": "clap", "z": "winner", "x": "stop", "R": "reset"}
HELP = ("KEYS: w welcome | s start | n next | p previous | r repeat | u pause | e resume | "
        "c clap | z winner | x stop | m MUTE mic | i UNMUTE mic | R reset game | q quit")


def key_loop(ctrl: Controller, stop: threading.Event):
    if not sys.stdin.isatty():
        stop.wait()
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        print(HELP)
        while not stop.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            ch = sys.stdin.read(1)
            if ch == "q":
                stop.set()
            elif ch == "?":
                print(HELP)
            elif ch == "m":
                MIC_MUTED.set()
                log.info("MIC MUTED - voice commands off (press i to unmute)")
            elif ch == "i":
                MIC_MUTED.clear()
                log.info("MIC ON - voice commands on")
            elif ch in KEYS:
                ctrl.submit(KEYS[ch])
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ============================ BIG SCREEN (web) ============================

def make_handler(game: Game, ctrl: Controller):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                if not HTML_FILE.exists():
                    return self._send(404, "text/plain", b"jet_arm_tambola_1.html not found next to this file")
                return self._send(200, "text/html; charset=utf-8", HTML_FILE.read_bytes())
            if self.path == "/state":
                data = game.snapshot()
                data["mic_muted"] = MIC_MUTED.is_set()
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
            ok = cmd in ALLOWED_CMDS and ctrl.submit(cmd)
            self._send(200 if ok else 409, "application/json", json.dumps({"ok": ok}).encode())

    return Handler


def start_web(game: Game, ctrl: Controller) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(game, ctrl))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("Big screen: http://localhost:%d (other devices: http://<jetson-ip>:%d)", PORT, PORT)
    return server


# ============================ MAIN ============================

def main():
    ap = argparse.ArgumentParser(description="JetArm Tombola main file")
    ap.add_argument("--live", action="store_true", help="really move the arm (default: dry run)")
    ap.add_argument("--test", action="store_true", help="check phrases and number words, no hardware")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format=log_fmt, datefmt="%H:%M:%S")

    if args.test:
        for n in (1, 32, 42, 90):
            print(n, "->", call_sentence(n))
        print("phrases:", len(LINGO), "| pause every", PAUSE_EVERY)
        return

    dry = not args.live
    log.info("Mode: %s", "DRY RUN (arm will not move)" if dry else "LIVE (arm WILL move)")
    stop = threading.Event()
    game = Game()
    arm = Arm(dry)
    voice = Voice()
    ctrl = Controller(game, voice, arm)
    voice.prewarm([call_sentence(n) for n in range(1, MAX_NUMBER + 1)] + [PAUSE_TEXT, RESUME_TEXT, WINNER_TEXT])
    server = start_web(game, ctrl)
    threading.Thread(target=mic_loop, args=(ctrl, stop), daemon=True).start()
    threading.Thread(target=key_loop, args=(ctrl, stop), daemon=True).start()
    print(HELP)
    try:
        arm.go_rest()
        voice.say("JetArm tombola ready. Open the big screen and say welcome.")
        while not stop.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.shutdown()
        try:
            arm.move(OFF_POSE, 1.5)
        except Exception:
            pass
        arm.close()


if __name__ == "__main__":
    main()
