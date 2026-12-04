#!/usr/bin/env python3
"""
JetArm Buddy - STEP 1: listen -> speak back -> wave -> tell jokes.

Hardware: Hiwonder JetArm (ROS2 image) on Jetson Orin Nano, USB mic + speaker.

One-time setup (do it while you have internet):
    sudo apt install espeak-ng libportaudio2
    pip3 install vosk sounddevice pyjokes
    # unzip vosk-model-small-en-us-0.15 and set MODEL_PATH below

Test each module on its own (in this order):
    python3 jetarm_buddy.py --test tts      # 1. does the speaker talk?
    python3 jetarm_buddy.py --test joke     # 2. jokes (online + saved + pyjokes)
    python3 jetarm_buddy.py --test mic      # 3. does the mic hear "hi", "good morning"?
    python3 jetarm_buddy.py --test wave     # 4. arm wave only (dry run unless --live)
    python3 jetarm_buddy.py                 # 5. everything together (dry run)
    python3 jetarm_buddy.py --live          # 6. everything, arm really moves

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
import random
import select
import shutil
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.request
import queue
from pathlib import Path

# ----------------------------- configuration -----------------------------

MODEL_PATH = "/home/ubuntu/aqu2kor/vosk-model-small-en-us-0.15"
SAMPLE_RATE = 16000
MIC_DEVICE = None  # None = system default; or an index/name from `python3 -m sounddevice`

# Servo bus topic (same as Hiwonder's bus_servo example)
SERVO_TOPIC = "/ros_robot_controller/bus_servo/set_position"

# Safety: the script starts in DRY RUN (only logs moves). Use --live to move the arm.
# Servo positions are 0-1000 (500 = centre, ~0.24 deg per unit). 10 = gripper.
# Tested poses for this arm:
REST_POSE = {1: 500, 2: 550, 3: 225, 4: 400, 5: 500, 10: 600}   # on script start
OFF_POSE = {1: 500, 2: 550, 3: 100, 4: 100, 5: 500, 10: 600}    # on script stop
RAISED_POSE = {1: 125, 2: 500, 3: 500, 4: 500, 5: 100, 10: 300}  # start of a wave
WAVE_LEFT = {1: 125, 2: 500, 3: 500, 4: 400, 5: 100, 10: 300}
WAVE_RIGHT = {1: 125, 2: 500, 3: 500, 4: 600, 5: 100, 10: 300}

WAVE_CYCLES = 4          # number of left-right swings
WAVE_HALF_PERIOD = 0.5   # seconds per half swing (raise it if the wave looks jerky)
POSE_MOVE_TIME = 1.5     # seconds for the big moves (rest / raised / off)

# Voice (espeak-ng): -s speed (words/min), -p pitch 0-99, -a volume 0-200
TTS_VOICE = "en-us"
TTS_SPEED = 150
TTS_PITCH = 10
TTS_VOLUME = 160

# Jokes
DATA_DIR = Path(__file__).resolve().parent / "data"
JOKES_FILE = DATA_DIR / "jokes.txt"  # one joke per line, "setup | punchline"
ONLINE_JOKES = True                  # fetch a fresh joke in the background when wifi works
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
    ("hello", ["hello", "hi", "hey"]),
]
GRAMMAR = [p for _, phrases in INTENTS for p in phrases] + ["[unk]"]
WAVE_INTENTS = {"hello", "morning", "afternoon", "evening", "bye"}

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
JOKE_INTROS = ["Here is one for you.", "Okay, get ready.", "Let me think of a good one."]
JOKE_REACTIONS = ["Ha ha ha.", "Thank you, I will be here all day.", "I have more, just ask."]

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
    """Text to speech through espeak-ng (offline, free)."""

    def __init__(self):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.exe:
            log.warning("espeak-ng not found (sudo apt install espeak-ng). Speech will only be printed.")

    def say(self, text):
        log.info("SAY: %s", text)
        if not self.exe:
            time.sleep(min(4.0, len(text) / 15))
            return
        subprocess.run(
            [self.exe, "-v", TTS_VOICE, "-s", str(TTS_SPEED), "-p", str(TTS_PITCH),
             "-a", str(TTS_VOLUME), text],
            check=False,
        )


# --------------------------------- jokes ---------------------------------

def split_joke(joke):
    """Return (setup, punchline or None)."""
    if "|" in joke:
        a, b = joke.split("|", 1)
        return a.strip(), b.strip()
    i = joke.find("?")
    if 0 < i < len(joke) - 1:
        return joke[: i + 1].strip(), joke[i + 1:].strip()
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
                headers={"Accept": "application/json", "User-Agent": "JetArm roadshow demo"},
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
    """Publishes servo positions over ROS2. In dry-run mode it only logs."""

    def __init__(self, dry_run):
        import rclpy
        from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
        from std_srvs.srv import Trigger

        self.dry_run = dry_run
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
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def move(self, pose, duration):
        """Send {servo_id: position} and block until the move should be done."""
        if self.dry_run:
            log.info("[dry run] move %s over %.2fs", pose, duration)
            time.sleep(duration)
            return
        msg = self._ServosPosition()
        msg.duration = float(duration)  # seconds, as in Hiwonder's example; verify on your image
        msg.position = [self._ServoPosition(id=i, position=int(p)) for i, p in pose.items()]
        self.pub.publish(msg)
        time.sleep(duration)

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
        try:
            self.node.destroy_node()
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
        self.busy = threading.Event()         # set while talking/waving (mic is ignored)
        self.reset_needed = threading.Event()  # tells the mic loop to flush its buffers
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
            else:
                self._speak_and_wave(random.choice(REPLIES[intent]), wave=intent in WAVE_INTENTS)
        except Exception:
            log.exception("Action failed")
        finally:
            self.mute_until = time.monotonic() + 0.8  # let the room echo die down
            self.busy.clear()
            self.reset_needed.set()
            self.lock.release()

    def _wave(self):
        if self.arm:
            self.arm.wave()
        else:
            log.info("[no arm] would wave")
            time.sleep(5)

    def _speak_and_wave(self, text, wave=True):
        t = threading.Thread(target=self.voice.say, args=(text,))
        t.start()
        if wave:
            self._wave()
        t.join()

    def _tell_joke(self):
        self.voice.say(random.choice(JOKE_INTROS))
        setup, punch = self.jokes.get()
        self.voice.say(setup)
        if punch:
            time.sleep(1.2)  # comedic pause
            self.voice.say(punch)
        time.sleep(0.4)
        self.voice.say(random.choice(JOKE_REACTIONS))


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
        samplerate=SAMPLE_RATE, blocksize=4000, device=MIC_DEVICE,
        dtype="int16", channels=1, callback=on_audio,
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
                    threading.Thread(target=on_intent, args=(intent,), daemon=True).start()


def run_listener(*args):
    stop = args[-1]
    try:
        listen_loop(*args)
    except Exception:
        log.exception("Mic listener stopped (check MODEL_PATH / MIC_DEVICE). Keyboard still works.")


# ------------------------------- keyboard -------------------------------

KEYMAP = {
    "h": "hello", "m": "morning", "a": "afternoon", "e": "evening",
    "j": "joke", "y": "how_are_you", "n": "name", "t": "thanks", "b": "bye",
}
HELP = ("Keys: h hello | m morning | a afternoon | e evening | j joke | "
        "y how are you | n name | t thanks | b bye | q quit")


def key_loop(buddy, stop):
    if not sys.stdin.isatty():
        stop.wait()
        return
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
            elif ch in KEYMAP:
                threading.Thread(target=buddy.do, args=(KEYMAP[ch],), daemon=True).start()
            elif ch == "?":
                print(HELP)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ----------------------------------- main -----------------------------------

def run_test(name, dry_run):
    voice = Voice()
    if name == "tts":
        voice.say("Hello! I am JetArm. This is a speaker test. Can you hear me clearly?")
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
            listen_loop(lambda i: log.info("INTENT -> %s", i), lambda: False, threading.Event(), stop)
        except KeyboardInterrupt:
            pass
    elif name == "wave":
        arm = Arm(dry_run)
        try:
            arm.go_rest()
            arm.wave()
            arm.go_off()
        finally:
            arm.close()


def main():
    ap = argparse.ArgumentParser(description="JetArm Buddy - step 1")
    ap.add_argument("--test", choices=["tts", "joke", "mic", "wave"], help="test one module")
    ap.add_argument("--live", action="store_true", help="really move the arm (default: dry run)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    dry_run = not args.live
    log.info("Mode: %s", "DRY RUN (arm will not move)" if dry_run else "LIVE (arm WILL move)")

    if args.test:
        run_test(args.test, dry_run)
        return

    arm = None
    try:
        arm = Arm(dry_run)
    except ImportError as e:
        if not dry_run:
            raise
        log.warning("ROS2 not available (%s) - running without an arm", e)

    voice = Voice()
    buddy = Buddy(arm, voice, JokeBook(JOKES_FILE))
    stop = threading.Event()
    try:
        if arm:
            arm.go_off()
            arm.go_rest()
        voice.say("Hello! I am JetArm, ready to greet you.")
        threading.Thread(
            target=run_listener,
            args=(buddy.do, buddy.mic_blocked, buddy.reset_needed, stop),
            daemon=True,
        ).start()
        key_loop(buddy, stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if arm:
            try:
                arm.go_off()
            except Exception:
                log.exception("Could not move to OFF_POSE")
            arm.close()


if __name__ == "__main__":
    main()
