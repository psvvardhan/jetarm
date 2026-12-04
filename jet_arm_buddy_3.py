#!/usr/bin/env python3
"""
JetArm Buddy - STEP 1 (v5): listen -> speak back -> wave -> jokes -> chat -> gestures -> sounds -> games.

Hardware: Hiwonder JetArm (ROS2 image) on Jetson Orin Nano, USB mic + speaker.

One-time setup (do it while you have internet):
    sudo apt install espeak-ng libportaudio2
    pip3 install vosk sounddevice numpy pyjokes
    pip3 install kokoro soundfile      # nicer voice; if missing, espeak-ng is used
    # Run '--test tts' ONCE while online: Kokoro downloads its model + voice to the
    # HuggingFace cache. After that you can run offline (export HF_HUB_OFFLINE=1).
    # unzip vosk-model-small-en-us-0.15 and set MODEL_PATH below

Test each module on its own (in this order):
    python3 jet_arm_buddy_5.py --test match    # 0. self-check of all phrases (no hardware)
    python3 jet_arm_buddy_5.py --test tts      # 1. does the speaker talk?
    python3 jet_arm_buddy_5.py --test sfx      # 2. laugh / applause / rimshot / jingle sounds
    python3 jet_arm_buddy_5.py --test joke     # 3. jokes + rimshot + laugh
    python3 jet_arm_buddy_5.py --test time     # 4. time, date, clock-aware greetings
    python3 jet_arm_buddy_5.py --test mic      # 5. does the mic hear your phrases?
    python3 jet_arm_buddy_5.py --test wave     # 6. arm wave only (dry run unless --live)
    python3 jet_arm_buddy_5.py --test gesture  # 7. nod / shake no / sway / wave
    python3 jet_arm_buddy_5.py --test crowd    # 8. NEW crowd energy meter (mic loudness -> arm height)
    python3 jet_arm_buddy_5.py --test simon    # 9. NEW Simon Says memory game (voice or keys)
    python3 jet_arm_buddy_5.py --test intents  # 10. every answer, one by one
    python3 jet_arm_buddy_5.py                 # 11. everything together (dry run)
    python3 jet_arm_buddy_5.py --live          # 12. everything, arm really moves

Pretend it is a different time of day (to test the clock-aware greetings at your desk):
    python3 jet_arm_buddy_5.py --time 09:30    # morning   (05:00-11:59)
    python3 jet_arm_buddy_5.py --time 15:00    # afternoon (12:00-16:59)
    python3 jet_arm_buddy_5.py --time 18:30    # evening   (17:00-20:59)
    python3 jet_arm_buddy_5.py --time 23:00    # night     (21:00-04:59)

Choose the voice engine with --tts (default is TTS_ENGINE below):
    python3 jet_arm_buddy_5.py --test tts --tts espeak    # robotic espeak-ng voice only
    python3 jet_arm_buddy_5.py --test tts --tts kokoro    # Kokoro (falls back to espeak-ng on errors)
    python3 jet_arm_buddy_5.py --live --tts espeak        # full run using espeak-ng

For the arm tests (wave, gesture, intents with --live, and the full run):
    sudo systemctl stop start_app_node.service      # stop the stock auto-start app
    ros2 launch sdk jetarm_sdk.launch.py             # terminal 1: hardware SDK
    python3 jet_arm_buddy_5.py ...                   # terminal 2: this script

Keyboard (works in the terminal, no Enter needed) - your reliable backup when the
room is noisy:
    h hello+wave   m good morning+wave   a afternoon   e evening   z good night
    g greet by the clock (it picks morning/afternoon/evening/night)
    j joke (+rimshot +laugh)   y how are you   n name   t thanks   b goodbye+wave
    w what can you do   c who made you   o how old are you
    r are you a robot (shake no, then nod yes)
    d time and date     s sing a song (sway + jingle + applause)
    f compliment (nod)  l laugh sound   p applause sound
    k Simon Says game (arm shows moves, you repeat them)
    x crowd energy meter (louder crowd = higher arm)
    ? help              q quit

Spoken phrases (the mic only understands these, on purpose, so it stays reliable):
    hi / hello / hey, good morning / afternoon / evening / night, how are you,
    what is your name, what can you do, who made you, how old are you,
    are you a robot, what is the time, sing a song, you are cool,
    tell me a joke, thank you, goodbye, play a game (Simon Says), make some noise (crowd meter)

During Simon Says answer with the words: left / right / up / down, or press
w a s d (or 1 2 3 4 = left right up down) on the keyboard.

The clock is always India time (IST = UTC+5:30), whatever time zone Linux is set to.

If you say the WRONG greeting for the time of day (for example "good morning" at
3 pm) the buddy shakes its head, corrects you, then greets you properly.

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
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ----------------------------- configuration -----------------------------

MODEL_PATH = "/home/ubuntu/aqu2kor/vosk-model-small-en-us-0.15"
SAMPLE_RATE = 16000
MIC_DEVICE = 26  # None = system default; or an index/name from `python3 -m sounddevice`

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

# NEW gestures - small moves around REST_POSE. NOT tested on your arm yet:
# run `--test gesture` in dry run, then --live with your hand near the power switch.
# If a move looks too big/small, change the amplitude (servo units, 100 = ~24 deg).
# If a nod looks like it goes the wrong way, make NOD_AMPLITUDE negative.
NOD_AMPLITUDE = 60       # servo 4 (wrist) up/down around rest
SHAKE_AMPLITUDE = 100    # servo 1 (base) left/right around rest
SWAY_AMPLITUDE = 120     # servo 1 (base) slow side to side (dance / song)
NOD_TIMES = 2
SHAKE_TIMES = 3
# Seconds a gesture is pretended to take when there is no arm connected
GESTURE_FALLBACK = {"wave": 5.0, "nod": 2.0, "shake": 2.5, "sway": 2.7}

# How moves are sent: "rclpy" (fast, default) or "cli" (ros2 topic pub, slower fallback)
ARM_BACKEND = "rclpy"
CLI_MIN_DURATION = 1.2   # cli backend: minimum servo glide time (CLI start-up lag)

# Voice engine: "kokoro" or "espeak". Override on the command line with --tts.
# With "kokoro", espeak-ng is still used as an automatic fallback if Kokoro is
# missing or errors. With "espeak", Kokoro is never loaded.
TTS_ENGINE = "kokoro"

# Kokoro voice settings
KOKORO_VOICE = "af_heart"
KOKORO_LANG = "a"           # "a" = American English
KOKORO_SPEED = 1.0
KOKORO_RATE = 24000         # Kokoro output sample rate
KOKORO_PRECACHE = True      # pre-generate the fixed phrases in the background after start
SPEAKER_DEVICE = None       # None = default output; or an index/name from `python3 -m sounddevice`
TTS_PRONUNCIATION = {"JetArm": "Jet Arm"}  # spoken spelling fixes (both engines)
READY_LINE = "Hello! I am JetArm, ready to greet you."

# espeak-ng voice: -s speed (words/min), -p pitch 0-99, -a volume 0-200
TTS_VOICE = "en-us"
TTS_SPEED = 150
TTS_PITCH = 75
TTS_VOLUME = 120

# Sound effects (generated in code, no files needed)
SFX_ENABLED = True
SFX_RATE = 24000
SFX_VOLUME = 0.6            # 0.0 - 1.0, turn down if the speaker crackles

# Clock: the buddy reads the system clock in UTC and adds this offset, so the time it
# speaks is always India time, whatever time zone Linux is set to. IST = UTC+5:30, no daylight saving.
TIMEZONE_OFFSET = timedelta(hours=5, minutes=30)

# Crowd energy meter ("make some noise")
CROWD_SECONDS = 6.0        # how long the crowd gets to make noise
CROWD_RANGE_DB = 40.0      # dB above the room noise that lifts the arm to the top (lower = more sensitive)
CROWD_MARGIN_DB = 4.0      # ignore the first few dB above the room noise (raise it if the arm twitches by itself)
CROWD_STEP = 0.2           # seconds between arm updates

# Simon Says memory game
SIMON_MOVES = ["left", "right", "up", "down"]
SIMON_START_LENGTH = 2     # moves to remember in round 1 (grows by 1 each round)
SIMON_ROUNDS = 5           # rounds to win the game
SIMON_LIVES = 2            # wrong answers allowed before game over
SIMON_TURN = 150           # servo 1 (base) units for left / right
SIMON_WRIST = 80           # servo 4 (wrist) units for up / down
SIMON_FLIP_LR = False      # set True if "left" moves to the right from where people stand
SIMON_FLIP_UD = False      # set True if "up" actually moves down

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
    ("night", ["good night"]),
    ("how_old", ["how old are you"]),
    ("how_are_you", ["how are you"]),
    ("name", ["what is your name"]),
    ("what_can_you_do", ["what can you do"]),
    ("who_made_you", ["who made you"]),
    ("robot", ["are you a robot"]),
    ("time", ["what is the time", "what time is it"]),
    ("sing", ["sing a song", "sing"]),
    ("simon", ["play a game"]),
    ("crowd", ["make some noise", "how loud"]),
    ("compliment", ["you are cool", "you are awesome", "you are amazing", "you are great"]),
    ("joke", ["tell me a joke", "joke"]),
    ("thanks", ["thank you", "thanks"]),
    ("bye", ["goodbye", "bye"]),
    ("hello", ["hello", "hi", "hey"]),
]
GRAMMAR = [p for _, phrases in INTENTS for p in phrases] + SIMON_MOVES + ["[unk]"]

# Greeting intents are checked against the clock (see Buddy._greet)
GREETING_INTENTS = {"morning", "afternoon", "evening", "night", "greet"}

# Pools of answers. Each time an intent fires, a different line is used; a line only
# comes back after all the others in its pool have been used (see Picker).
POOLS = {
    "hello": [
        "Hello, Innovators!I am Jet Arm, reporting for duty! Welcome to the Technical and Innovation Community Stall at MANA Hyderabad !",
        #"Hi there! Welcome. I am JetArm, and I am happy to see you today.",
        #"Hello and welcome! Thank you for stopping by.",
        #"Hey! You made it! I was getting bored waving at the wall.",
        #"Hello, human! Please enjoy the roadshow, and do not forget to wave back.",
    ],
    "morning": [
        "Good morning! Welcome to the community roadshow. I hope you have a wonderful day.",
        "Good morning, and welcome! It is great to see you.",
        "Good morning! I have been up since the power switch was flipped. No coffee needed.",
    ],
    "afternoon": [
        "Good afternoon! Welcome to the community roadshow. Thank you for visiting.",
        "Good afternoon, and welcome! I hope you are enjoying the event.",
        "Good afternoon! Perfect time for a visit, and I promise my jokes are fresh.",
    ],
    "evening": [
        "Good evening! Welcome, and thank you for joining us.",
        "Good evening, and welcome! The roadshow is always better when you are here.",
        "Good evening! I hope your day was good. Mine was full of waving.",
    ],
    "night": [
        "Good night! It is late, but I am still here to greet you. Welcome!",
        "Good night, and welcome! Even robots stay up late for good company.",
        "Good night! Thank you for visiting. Sleep well when you get home.",
    ],
    "how_are_you": [
        "I am running at full power, thank you for asking. How are you today?",
        "Feeling electric! My battery is happy and my servos are warmed up. How are you?",
        "I am great! No bugs today, which is rare. How about you?",
        "Better now that you asked. Most people just say hi and walk away.",
    ],
    "name": [
        "My name is JetArm. I am a robotic arm, powered by a Jetson Orin Nano.",
        "I am JetArm! Please do not call me Arm, I have a full name.",
        "They call me JetArm. Short for Jet, plus Arm. Very creative, I know.",
    ],
    "thanks": [
        "You are most welcome!",
        "My pleasure. Happy to help.",
        "Anytime! Being helpful is literally my job description.",
        "No problem! Thank you for being such a nice audience.",
    ],
    "bye": [
        "Goodbye! Thank you for visiting. Have a great day.",
        "Thank you for stopping by. See you again soon!",
        "Bye bye! Do not be a stranger. Come back and say hi.",
        "Goodbye! I will keep waving until you are out of sight.",
    ],
    "what_can_you_do": [
        "I can wave, nod, shake my head, tell jokes, sing, and tell the time. I cannot do your homework though. I checked.",
        "Fun fact: I move using servo motors, small motors that know exactly how far to turn. I can wave all day without getting tired. Unlike you after a long roadshow.",
        "I can listen, talk, and dance a little. My dance moves are limited to one joint at a time. Very retro.",
        "I think with a Jetson Orin Nano, a tiny computer made for artificial intelligence. It is small, but so is my ego.",
        "I can tell jokes, sing songs, and answer questions. I cannot make coffee, but I am working on my attitude.",
        "Fact: I can hear you without the internet. My ears work offline, so no wifi drama today.",
        "I greet people all day long. Basically I am a very polite door that does not open.",
        "I can tell you the time, the date, and when you said the wrong greeting. I will correct you. Nicely. Mostly.",
        "Ask me for a joke, a song, or the time. I also accept compliments. Those are my favourite.",
        "Fact: robot arms like me are used in factories to pick, place, and assemble things. Today, my job is to pick up your mood.",
    ],
    "who_made_you": [
        "Hiwonder built my body, and the people at this stall taught me to talk. So basically I have a lot of parents, and no pocket money.",
        "Fact: my hardware is a JetArm kit from Hiwonder. My jokes are homemade. Please blame the humans.",
        "Some very smart humans put me together, screw by screw. I am told it took patience and many cups of coffee.",
        "My body came from Hiwonder, my brain is a Jetson computer, and my personality is entirely the fault of the team here.",
        "I was made by humans, which explains why I am a little dramatic.",
        "Engineers built my body and wrote my code. They say I am a work in progress. Just like everyone, to be fair.",
        "Fact: I use ROS two, a popular toolkit that robots use to talk to their motors. It is basically my nervous system.",
        "A team of humans made me. I did not get a say, but honestly, I think they did a great job.",
    ],
    "how_old": [
        "In robot years I am brand new. In human years, I am still waiting for my first birthday cake.",
        "I do not count my age. I count my battery percentage. That is my real birthday worry.",
        "Old enough to wave, young enough to still be cool. Do not ask for my ID.",
        "I was switched on today, so I am just a few hours old. Very energetic baby.",
        "Fact: robot arms have worked in factories since nineteen sixty one, so my relatives are older than my jokes.",
        "I am as old as my last software update.",
        "Old enough to know better, young enough to ignore it.",
        "My age is a secret. Robots also do not like that question. Just kidding, I have no feelings about it.",
    ],
    "robot": [
        ("No, I am not a robot!",
         "Haha, just kidding! Yes, I am a robot. Not a human like you."),
        ("Robot? Me? Never! I am totally human.",
         "Okay okay, you caught me. I am a robot, and proud of it. You are the human here."),
        ("Absolutely not. I am just a very tall person.",
         "Fine, the truth. I am a robot. Beep boop. You are the human, and a very nice one."),
        ("No no no, I am not a robot.",
         "Yes, it is a fact. I am a robot, made of metal and code, not a human like you."),
        ("Me, a robot? No way!",
         "Okay, I admit it. Yes, I am a robot. And you, my friend, are a human. Humans are cool too."),
        ("I am not a robot. I am a toaster with ambition.",
         "Alright, fine. I am a robot. No bread involved."),
    ],
    "compliment": [
        "Aww, thank you! My cooling fan is blushing.",
        "You are too kind. I will remember this the next time someone says my jokes are bad.",
        "Thank you! You have excellent taste, for a human.",
        "Stop it, you are making my servos wiggle.",
        "I know, right? But you are pretty cool yourself.",
        "Compliment accepted and saved to my happy memory.",
        "Thanks! I would blush, but I only have metal.",
        "That just made my day. Battery level, one hundred percent happy.",
    ],
    "sing": [
        "Jet, jet, jet arm. I wave my arm with charm. Hello, hello, to you. I am a robot, and I am cool too. La la la!",
        "I am a little robot, standing by the stall. I wave hello to everyone, the big ones and the small. Beep boop beep, la la la!",
        "Servo, servo, turn around. Swing it left, and swing it right. Roadshow day is here, and everything is bright!",
        "Oh, roadshow, roadshow, so much fun today. Robots and people, side by side. Clap your hands, hip hip hooray!",
        "Zero, one, zero, one, I am a robot having fun. Ones and zeros all day long, this is my robot song!",
    ],
    "simon_intro": [
        "Let us play Simon Says! Watch my arm carefully, then say the moves in the same order. Say left, right, up, or down. Or use the keys W, A, S, D.",
        "Game time! I will move my arm, and you repeat the moves in order. Say left, right, up, or down. Keyboard players, use W A S D.",
    ],
    "simon_watch": ["Watch carefully!", "Eyes on the arm!", "Ready? Watch closely.", "Here we go. No blinking!"],
    "simon_turn": ["Your turn!", "Now you!", "Go ahead, show me what you remember.", "Over to you!"],
    "simon_right": [
        "Perfect! You are good at this.",
        "Correct! My circuits are impressed.",
        "Yes! Nailed it.",
        "Exactly right! Let us make it harder.",
    ],
    # {seq} = the moves, for example "left, up, up"
    "simon_wrong": [
        "Oops! Not quite. The moves were {seq}.",
        "So close! It was {seq}.",
        "Beep boop, wrong answer. The moves were {seq}.",
        "Ouch. I moved {seq}. Let us try again.",
    ],
    "simon_win": [
        "You beat me! You finished all {rounds} rounds. You have a better memory than my hard drive.",
        "Incredible! All {rounds} rounds complete. I bow to you, human.",
    ],
    "simon_lose": [
        "Game over! You got {score} rounds right. Not bad for a human.",
        "That is the game! You reached {score} rounds. Come back and beat your record.",
        "Game over. You scored {score}. Do not worry, even robots forget sometimes.",
    ],
    "crowd_intro": [
        "Let us measure your crowd energy! When I say go, make as much noise as you can. The louder you are, the higher my arm goes.",
        "Time for the noise test! Shout, clap, cheer. The louder you are, the higher I rise.",
    ],
    # {score} = 0-100
    "crowd_low": [
        "Hmm, {score} out of one hundred. Is everyone asleep? Let us try again, louder this time.",
        "Only {score}. I have heard louder libraries.",
    ],
    "crowd_mid": [
        "Not bad! Your energy score is {score}. I think you can do better.",
        "{score} out of one hundred. Warming up nicely.",
    ],
    "crowd_high": [
        "Nice noise! Your crowd energy is {score} out of one hundred.",
        "Great energy! {score} points. My microphone is still ringing.",
    ],
    "crowd_max": [
        "Wow! {score} out of one hundred! That was deafening, in the best way.",
        "Incredible! {score} points! I felt that in my servos.",
    ],
    "crowd_record": ["That is a new record for today!", "New high score! Everyone give yourselves a hand."],
    # Templates: {t} = time, {d} = date
    "time": [
        "It is {t}, India time. Today is {d}.",
        "My clock says {t}. The date is {d}.",
        "The time is {t} on {d}. Time flies when you are having fun.",
        "It is {t}, {d}. Do not be late for the next stall!",
        "Right now it is {t}. Today is {d}. I never need a watch, I am built in.",
    ],
    # Templates: {said} = what you said, {actual} = what it really is
    "correction": [
        "Not {said}, bro! Check the clock. It is {actual} right now.",
        "Haha, {said}? Nice try, but it is {actual}.",
        "Whoa, hold on! It is not {said}. It is {actual}, my friend.",
        "Bro, my clock says {actual}, not {said}. Let me fix that for you.",
        "Time travel detected! It is not {said}, it is {actual}.",
        "Good try, but it is not {said}. It is {actual}. I do not make the rules, I just read the clock.",
    ],
}
PERIOD_PHRASE = {"morning": "morning", "afternoon": "afternoon",
                 "evening": "evening", "night": "night time"}

# Spoken (sadly) while the arm goes to OFF_POSE when the script stops.
SAD_GOODBYES = [
    "Oh no... it is time for me to go to sleep. Thank you for being with me today. "
    "I will miss you all. Goodbye, my friends.",
    "My battery is fading... and my arm is growing tired. It was wonderful meeting you. "
    "Please do not forget me. Goodbye.",
    "Powering down now... It will be so quiet and lonely in the dark. "
    "Thank you for everything. Goodbye.",
]
JOKE_INTROS = ["Here is one for you.", "Okay, get ready.", "Let me think of a good one.",
               "Oh, I have a good one.", "Warning, a joke is loading."]
JOKE_REACTIONS = ["Ha ha ha.", "Thank you, I will be here all day.", "I have more, just ask.",
                  "I laughed so you do not have to.", "I will be here all week. Tip your robot."]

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


def spoken_time(now):
    h = now.hour % 12 or 12
    return f"{h}:{now.minute:02d} {'A M' if now.hour < 12 else 'P M'}"


def spoken_date(now):
    return f"{now.strftime('%A')}, {now.day} {now.strftime('%B')} {now.year}"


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

class Voice:
    """Text to speech. Engine is "kokoro" or "espeak".

    "kokoro": Kokoro first; espeak-ng if Kokoro is missing or fails.
    "espeak": espeak-ng only (Kokoro is never loaded).
    """

    MAX_CACHE = 400

    def __init__(self, engine=TTS_ENGINE):
        self.engine = engine
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        self.kokoro = None
        self.cache = {}                 # text -> float32 audio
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
        if not self.kokoro and not self.exe:
            log.warning("No voice engine found (sudo apt install espeak-ng). Speech will only be printed.")

    # ---- Kokoro ----
    def _synth(self, text):
        import numpy as np
        spoken = text
        for k, v in TTS_PRONUNCIATION.items():
            spoken = spoken.replace(k, v)
        chunks = []
        with self.gen_lock:
            for _gs, _ps, audio in self.kokoro(spoken, voice=KOKORO_VOICE, speed=KOKORO_SPEED):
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
        sd.play(audio, samplerate=KOKORO_RATE, device=SPEAKER_DEVICE)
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
            time.sleep(min(4.0, len(text) / 15))
            return
        r = subprocess.run(
            [self.exe, "-v", TTS_VOICE, "-s", str(TTS_SPEED), "-p", str(TTS_PITCH),
             "-a", str(TTS_VOLUME), spoken],
            stderr=subprocess.PIPE, text=True, check=False,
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
    out.append("Three, two, one, go!")
    out += JOKE_INTROS + JOKE_REACTIONS + SAD_GOODBYES
    for j in BUILTIN_JOKES:
        out += [x for x in split_joke(j) if x]
    return out


# ------------------------------- sound effects -------------------------------

def _norm(np, a, peak=0.9):
    m = float(np.max(np.abs(a))) or 1.0
    return (a / m * peak).astype("float32")


def make_laugh():
    """Six falling 'ha' bursts."""
    import numpy as np
    rng = np.random.default_rng(7)
    parts = []
    f0 = 270.0
    for i in range(6):
        dur = 0.11
        n = int(dur * SFX_RATE)
        t = np.arange(n) / SFX_RATE
        f = (f0 + rng.uniform(-12, 12)) * (1 - 0.25 * t / dur)
        phase = 2 * np.pi * np.cumsum(f) / SFX_RATE
        voice = sum(np.sin(k * phase) / k for k in (1, 2, 3, 4))
        breath = rng.standard_normal(n) * 0.15
        env = np.sin(np.pi * t / dur) ** 2
        parts.append((voice + breath) * env * (1.0 - 0.07 * i))
        parts.append(np.zeros(int(0.07 * SFX_RATE)))
        f0 -= 12
    return _norm(np, np.concatenate(parts))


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
        out[s:s + length] += rng.standard_normal(length) * decay * rng.uniform(0.3, 1.0)
    t = np.arange(n) / SFX_RATE
    fade = np.clip((dur - t) / 0.8, 0.0, 1.0)
    out += rng.standard_normal(n) * 0.10 * fade
    out = np.convolve(out, np.ones(3) / 3, mode="same")
    return _norm(np, out, 0.85)


def make_rimshot():
    """Ba-dum-tss: tom, snare, cymbal."""
    import numpy as np
    rng = np.random.default_rng(3)
    sr = SFX_RATE

    def tom(f0, f1, dur):
        n = int(dur * sr)
        t = np.arange(n) / sr
        f = f1 + (f0 - f1) * np.exp(-t * 30)
        return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.08)

    def snare():
        n = int(0.2 * sr)
        t = np.arange(n) / sr
        return rng.standard_normal(n) * np.exp(-t / 0.05) * 0.7 + tom(230, 180, 0.2)[:n] * 0.6

    def cymbal():
        n = int(1.0 * sr)
        t = np.arange(n) / sr
        return np.diff(rng.standard_normal(n), prepend=0.0) * np.exp(-t / 0.22) * 0.6

    buf = np.zeros(int(1.5 * sr))

    def mix(snd, at):
        s = int(at * sr)
        e = min(len(buf), s + len(snd))
        buf[s:e] += snd[:e - s]

    mix(tom(160, 110, 0.25), 0.00)
    mix(snare(), 0.18)
    mix(cymbal(), 0.45)
    return _norm(np, buf)


def make_jingle():
    """Short happy arpeggio, used as a song intro."""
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


SFX_BUILDERS = {"laugh": make_laugh, "applause": make_applause,
                "rimshot": make_rimshot, "jingle": make_jingle}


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
            sd.play(audio * SFX_VOLUME, samplerate=SFX_RATE, device=SPEAKER_DEVICE)
            sd.wait()
        except Exception as e:
            log.warning("Sound effect '%s' failed (%s)", name, e)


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

def pose_shift(base, shifts):
    """Copy of a pose with some servos moved by +/- units (kept inside 0-1000)."""
    p = dict(base)
    for k, v in shifts.items():
        p[k] = max(0, min(1000, p[k] + v))
    return p


def lerp_pose(a, b, t):
    """Pose a fraction t (0-1) of the way from pose a to pose b, same servo path as a real move."""
    return {k: int(round(a[k] + (b[k] - a[k]) * t)) for k in a}


def simon_pose(move):
    lr = -1 if SIMON_FLIP_LR else 1
    ud = -1 if SIMON_FLIP_UD else 1
    shifts = {"left": {1: -SIMON_TURN * lr}, "right": {1: SIMON_TURN * lr},
              "up": {4: SIMON_WRIST * ud}, "down": {4: -SIMON_WRIST * ud}}[move]
    return pose_shift(REST_POSE, shifts)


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
                raise RuntimeError("'ros2' command not found - source your ROS2 setup.zsh first")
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
            items = ", ".join(f"{{id: {i}, position: {int(p)}}}" for i, p in pose.items())
            yaml = f"{{duration: {d}, position: [{items}]}}"
            log.debug("ros2 topic pub %s", yaml)
            subprocess.run(
                ["ros2", "topic", "pub", "-t", "3", "-r", "20", SERVO_TOPIC,
                 "ros_robot_controller_msgs/msg/ServosPosition", yaml],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False,
            )
        else:
            log.debug("1 building msg")
            msg = self._ServosPosition()
            msg.duration = float(duration)
            log.debug("2 filling positions")
            msg.position = [self._ServoPosition(id=i, position=int(p)) for i, p in pose.items()]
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

    def sway(self, cycles=1):
        """Slow side to side, used while singing. One cycle is about 2.7 s."""
        log.info("Swaying")
        left = pose_shift(REST_POSE, {1: -SWAY_AMPLITUDE})
        right = pose_shift(REST_POSE, {1: SWAY_AMPLITUDE})
        for _ in range(cycles):
            self.move(left, 0.9)
            self.move(right, 0.9)
            self.move(REST_POSE, 0.9)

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


# --------------------------------- behaviour ---------------------------------

class Buddy:
    """Turns an intent (hello, joke, ...) into speech + arm motion + sounds. One action at a time."""

    def __init__(self, arm, voice, jokes, fx):
        self.arm, self.voice, self.jokes, self.fx = arm, voice, jokes, fx
        self.picker = Picker()
        self.lock = threading.Lock()
        self.busy = threading.Event()         # set while talking/waving (mic is ignored)
        self.reset_needed = threading.Event()  # tells the mic loop to flush its buffers
        self.mute_until = 0.0
        self.answering = threading.Event()     # set while a game waits for the player's answer
        self.answer_q = queue.Queue()          # moves heard by the mic or typed on the keyboard
        self.best_crowd = 0

    def mic_blocked(self):
        if self.answering.is_set():  # a game is waiting for the player: the mic must listen
            return time.monotonic() < self.mute_until
        return self.busy.is_set() or time.monotonic() < self.mute_until

    def pick(self, key):
        return self.picker.pick(key, POOLS[key])

    def do(self, intent):
        if not self.lock.acquire(blocking=False):
            log.info("Busy - ignoring '%s'", intent)
            return
        self.busy.set()
        try:
            log.info("Action: %s", intent)
            if intent == "joke":
                self._tell_joke()
            elif intent in GREETING_INTENTS:
                self._greet(intent)
            elif intent == "robot":
                self._robot()
            elif intent == "simon":
                self._simon()
            elif intent == "crowd":
                self._crowd()
            elif intent == "time":
                self._tell_time()
            elif intent == "sing":
                self._sing()
            elif intent == "compliment":
                self._speak_and_do(self.pick("compliment"), "nod")
            elif intent in ("hello", "bye"):
                self._speak_and_do(self.pick(intent), "wave")
            elif intent in ("laugh", "applause"):
                self.fx.play(intent)
            else:  # how_are_you, name, thanks, what_can_you_do, who_made_you, how_old
                self._speak_and_do(self.pick(intent))
        except Exception:
            log.exception("Action failed")
        finally:
            self.mute_until = time.monotonic() + 0.8  # let the room echo die down
            self.busy.clear()
            self.reset_needed.set()
            self.lock.release()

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
            line = self.pick("correction").format(said=said, actual=PERIOD_PHRASE[actual])
            log.info("Wrong greeting: said %s, it is %s", said, actual)
            self._speak_and_do(line, "shake")
            time.sleep(0.3)
        self._speak_and_do(self.pick(actual), "wave")

    def _robot(self):
        deny, admit = self.pick("robot")
        self._speak_and_do(deny, "shake")
        time.sleep(0.5)
        self._speak_and_do(admit, "nod")

    def _tell_time(self):
        now = get_now()
        line = self.pick("time").format(t=spoken_time(now), d=spoken_date(now))
        self._speak_and_do(line)

    def _sing(self):
        self.fx.play("jingle")
        self._speak_and_do(self.pick("sing"), "sway", loop=True)
        time.sleep(0.3)
        self.fx.play("applause")

    def _tell_joke(self):
        self.voice.say(self.picker.pick("joke_intro", JOKE_INTROS))
        setup, punch = self.jokes.get()
        self.voice.say(setup)
        if punch:
            time.sleep(1.2)  # comedic pause
            self.voice.say(punch)
            time.sleep(0.3)
            self.fx.play("rimshot")
        self.fx.play("laugh")
        time.sleep(0.3)
        self.voice.say(self.picker.pick("joke_reaction", JOKE_REACTIONS))

    # ---- games ----
    def on_text(self, text):
        """Called by the mic loop for every recognised sentence. True = the game used it."""
        if not self.answering.is_set():
            return False
        for w in text.split():
            if w in SIMON_MOVES:
                self.answer_q.put(w)
        return True

    def _arm_move(self, pose, duration):
        if self.arm:
            self.arm.move(pose, duration)
        else:
            time.sleep(duration)

    def _simon_show(self, move):
        log.info("Simon shows: %s", move)
        self._arm_move(simon_pose(move), 0.5)
        time.sleep(0.25)
        self._arm_move(REST_POSE, 0.5)
        time.sleep(0.2)

    def _collect_answers(self, n):
        """Wait for n moves, spoken or typed (w a s d / 1 2 3 4). Returns the list heard."""
        while not self.answer_q.empty():
            self.answer_q.get_nowait()
        self.mute_until = time.monotonic() + 0.8  # skip the echo of our own "your turn"
        self.reset_needed.set()
        self.answering.set()
        got = []
        deadline = time.monotonic() + 6 + 2 * n
        try:
            while len(got) < n and time.monotonic() < deadline:
                try:
                    w = self.answer_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                got.append(w)
                log.info("Player said: %s (%d of %d)", w, len(got), n)
                deadline = max(deadline, time.monotonic() + 3.0)
        finally:
            self.answering.clear()
        return got

    def _simon(self):
        """Memory game: the arm shows a growing sequence, the player repeats it."""
        self.voice.say(self.pick("simon_intro"))
        lives, length, won = SIMON_LIVES, SIMON_START_LENGTH, 0
        while lives > 0 and won < SIMON_ROUNDS:
            seq = [random.choice(SIMON_MOVES) for _ in range(length)]
            log.info("Simon round %d (lives %d): %s", won + 1, lives, seq)
            self.voice.say(self.pick("simon_watch"))
            time.sleep(0.3)
            for m in seq:
                self._simon_show(m)
            self.voice.say(self.pick("simon_turn"))
            got = self._collect_answers(len(seq))
            log.info("Player answer: %s | expected: %s", got, seq)
            if got == seq:
                won += 1
                length += 1
                if won < SIMON_ROUNDS:
                    self._speak_and_do(self.pick("simon_right"), "nod")
            else:
                lives -= 1
                self._speak_and_do(self.pick("simon_wrong").format(seq=", ".join(seq)), "shake")
        if won >= SIMON_ROUNDS:
            self.fx.play("applause")
            self._speak_and_do(self.pick("simon_win").format(rounds=SIMON_ROUNDS), "wave")
        else:
            self._speak_and_do(self.pick("simon_lose").format(score=won))

    def _crowd(self):
        """Crowd energy meter: the louder the room, the higher the arm rises."""
        if not METER.ready:
            self.voice.say("I cannot hear my microphone right now.")
            return
        self.voice.say(self.pick("crowd_intro"))
        time.sleep(0.8)
        readings = []
        t_end = time.monotonic() + 1.0   # measure the room's background noise
        while time.monotonic() < t_end:
            readings.append(METER.level)
            time.sleep(0.1)
        ambient = sum(readings) / len(readings)
        floor = ambient + CROWD_MARGIN_DB
        log.info("Room noise %.1f dB, arm starts rising at %.1f dB, tops out at %.1f dB",
                 ambient, floor, floor + CROWD_RANGE_DB)
        self.voice.say("Three, two, one, go!")
        time.sleep(0.6)
        shown, peak, vals = 0.0, 0.0, []
        end = time.monotonic() + CROWD_SECONDS
        last_log = 0.0
        while time.monotonic() < end:
            lv = max(0.0, min(1.0, (METER.level - floor) / CROWD_RANGE_DB))
            vals.append(lv)
            peak = max(peak, lv)
            shown = max(lv, shown - 0.15)   # rises fast, falls slowly
            if time.monotonic() - last_log > 0.6:
                last_log = time.monotonic()
                log.info("Crowd [%-20s] %3d%%", "#" * int(shown * 20), int(shown * 100))
            self._arm_move(lerp_pose(REST_POSE, RAISED_POSE, shown), CROWD_STEP)
        self._arm_move(REST_POSE, POSE_MOVE_TIME)
        score = int(round(100 * (0.6 * peak + 0.4 * (sum(vals) / len(vals)))))
        log.info("Crowd energy score: %d", score)
        pool = ("crowd_low" if score < 25 else "crowd_mid" if score < 50
                else "crowd_high" if score < 75 else "crowd_max")
        if score >= 50:
            self.fx.play("applause")
        self._speak_and_do(self.pick(pool).format(score=score), "wave" if score >= 75 else None)
        if score > self.best_crowd:
            if self.best_crowd > 0:
                self.voice.say(self.pick("crowd_record"))
            self.best_crowd = score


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


def listen_loop(on_intent, blocked, reset_needed, stop, on_text=None):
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
        try:
            METER.update(np.frombuffer(raw, dtype="int16"))  # loudness, used by the crowd meter
        except Exception:
            pass
        if not blocked():  # ignore our own voice and servo noise
            audio_q.put(raw)

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE, blocksize=2000, device=MIC_DEVICE,
        dtype="int16", channels=1, callback=on_audio,
    ):
        log.info("Listening... say: hi / good morning / what can you do / are you a robot / "
                 "what is the time / sing a song / you are cool / tell me a joke / bye")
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
                if on_text and on_text(text):  # a game is waiting for answers
                    log.info("Heard (game): %r", text)
                    continue
                intent = match_intent(text)
                log.info("Heard: %r -> %s", text, intent)
                if intent:
                    threading.Thread(target=on_intent, args=(intent,), daemon=True).start()


def run_listener(buddy, stop):
    try:
        listen_loop(buddy.do, buddy.mic_blocked, buddy.reset_needed, stop, on_text=buddy.on_text)
    except Exception:
        log.exception("Mic listener stopped (check MODEL_PATH / MIC_DEVICE). Keyboard still works.")


# ------------------------------- keyboard -------------------------------

KEYMAP = {
    "h": "hello", "m": "morning", "a": "afternoon", "e": "evening", "z": "night",
    "g": "greet",
    "j": "joke", "y": "how_are_you", "n": "name", "t": "thanks", "b": "bye",
    "w": "what_can_you_do", "c": "who_made_you", "o": "how_old",
    "r": "robot", "d": "time", "s": "sing", "f": "compliment",
    "l": "laugh", "p": "applause",
    "k": "simon", "x": "crowd",
}
# While Simon Says waits for your answer these keys are moves (or say the words)
GAME_KEYS = {"a": "left", "d": "right", "w": "up", "s": "down",
             "1": "left", "2": "right", "3": "up", "4": "down"}
HELP = (
    "Keys:\n"
    "  h hello | m morning | a afternoon | e evening | z night | g greet by clock\n"
    "  j joke | y how are you | n name | t thanks | b bye\n"
    "  w what can you do | c who made you | o how old | r are you a robot\n"
    "  d time+date | s sing | f compliment | l laugh | p applause\n"
    "  k Simon Says game | x crowd energy meter\n"
    "  (in Simon Says: w up | a left | s down | d right, or 1 2 3 4 = left right up down)\n"
    "  ? help | q quit"
)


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
            elif buddy.answering.is_set() and ch in GAME_KEYS:
                buddy.answer_q.put(GAME_KEYS[ch])
            elif ch in KEYMAP:
                threading.Thread(target=buddy.do, args=(KEYMAP[ch],), daemon=True).start()
            elif ch == "?":
                print(HELP)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ----------------------------------- tests -----------------------------------

ALL_INTENTS = [
    "hello", "morning", "afternoon", "evening", "night", "greet", "how_are_you", "name",
    "what_can_you_do", "who_made_you", "how_old", "robot", "time", "sing",
    "compliment", "joke", "crowd", "simon", "laugh", "applause", "thanks", "bye",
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
        "hello": "hello", "hi": "hello", "hey": "hello", "hi there": "hello",
        "good morning": "morning", "good afternoon": "afternoon",
        "good evening": "evening", "good night": "night",
        "how are you": "how_are_you", "what is your name": "name",
        "what can you do": "what_can_you_do", "who made you": "who_made_you",
        "how old are you": "how_old", "are you a robot": "robot",
        "what is the time": "time", "what time is it": "time",
        "sing a song": "sing", "you are cool": "compliment",
        "play a game": "simon", "make some noise": "crowd", "how loud": "crowd",
        "left": None, "left right up": None,
        "you are awesome": "compliment", "tell me a joke": "joke",
        "thank you": "thanks", "goodbye": "bye", "bye": "bye",
        "the weather is nice": None, "high": None,
    }
    for phrase, expected in cases.items():
        got = match_intent(phrase)
        check(f"{phrase!r}", got == expected, f"-> {got}")

    print("Clock periods")
    for hour, expected in [(0, "night"), (4, "night"), (5, "morning"), (11, "morning"),
                           (12, "afternoon"), (16, "afternoon"), (17, "evening"),
                           (20, "evening"), (21, "night"), (23, "night")]:
        check(f"{hour:02d}:00", period_for(hour) == expected, f"-> {period_for(hour)}")

    print("Every intent has answers")
    special = {"joke", "greet", "laugh", "applause", "crowd", "simon"}
    for i in ALL_INTENTS:
        check(i, i in special or i in POOLS)
    for _, phrases in INTENTS:
        pass
    mapped = {i for i, _ in INTENTS}
    for i in mapped:
        check(f"mic intent '{i}' is handled", i in ALL_INTENTS)
    for key in KEYMAP.values():
        check(f"key action '{key}' is handled", key in ALL_INTENTS)

    print("No-repeat picker (40 picks per pool, never the same line twice in a row)")
    for key, options in POOLS.items():
        p = Picker()
        seq = [p.pick(key, options) for _ in range(40)]
        ok = len(options) < 2 or all(a != b for a, b in zip(seq, seq[1:]))
        check(f"{key} ({len(options)} lines)", ok)

    print("Template pools format correctly")
    now = get_now()
    dummy = dict(t=spoken_time(now), d=spoken_date(now), said="morning", actual="afternoon",
                 score=50, rounds=5, seq="left, up")
    bad = []
    for key, lines in POOLS.items():
        for line in _flatten(lines):
            try:
                line.format(**dummy)
            except Exception:
                bad.append(key)
    check("all {templates} fill in", not bad, str(sorted(set(bad))) if bad else "")

    print("India time and game maths")
    if _CLOCK_OFFSET == timedelta(0):
        expect = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=5, minutes=30)
        check("clock = UTC + 5:30", abs((get_now() - expect).total_seconds()) < 5,
              f"-> {get_now().strftime('%H:%M')} (system local clock says {datetime.now().strftime('%H:%M')})")
    for m in SIMON_MOVES:
        pose = simon_pose(m)
        check(f"simon pose '{m}' inside 0-1000", all(0 <= v <= 1000 for v in pose.values()))
    check("arm path starts at rest", lerp_pose(REST_POSE, RAISED_POSE, 0.0) == REST_POSE)
    check("arm path ends at raised", lerp_pose(REST_POSE, RAISED_POSE, 1.0) == RAISED_POSE)

    print("Vosk vocabulary (are all grammar words known to the model?)")
    words_file = Path(MODEL_PATH) / "graph" / "words.txt"
    if not words_file.exists():
        print(f"  [SKIP] {words_file} not found - check MODEL_PATH")
    else:
        vocab = {ln.split()[0] for ln in words_file.read_text(errors="ignore").splitlines() if ln.strip()}
        missing = sorted({w for p in GRAMMAR if p != "[unk]" for w in p.split() if w not in vocab})
        check("all words in vocabulary", not missing, f"missing: {missing}" if missing else "")

    print()
    print("ALL GOOD" if not fails else f"{fails} CHECK(S) FAILED")


def run_test(name, dry_run, backend, tts):
    if name == "match":
        run_self_check()
        return

    if name == "sfx":
        fx = SoundFX()
        for s in ("laugh", "applause", "rimshot", "jingle"):
            fx.play(s)
            time.sleep(0.6)
        return

    if name == "mic":
        stop = threading.Event()
        try:
            listen_loop(lambda i: log.info("INTENT -> %s", i), lambda: False, threading.Event(), stop)
        except KeyboardInterrupt:
            pass
        return

    if name in ("wave", "gesture"):
        arm = make_arm(dry_run, backend)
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
                arm.sway(cycles=2)
                time.sleep(0.8)
                arm.wave()
            arm.go_off()
        finally:
            arm.close()
        return

    if name in ("crowd", "simon"):
        arm = make_arm(dry_run, backend)
        buddy = Buddy(arm, Voice(tts), None, SoundFX())
        stop = threading.Event()
        threading.Thread(target=run_listener, args=(buddy, stop), daemon=True).start()
        keys = threading.Thread(target=key_loop, args=(buddy, stop), daemon=True)
        keys.start()  # keyboard answers work in the test too
        log.info("Waiting for the microphone...")
        for _ in range(100):
            if METER.ready:
                break
            time.sleep(0.2)
        try:
            if arm:
                arm.go_rest()
            buddy.do(name)
            if arm:
                arm.go_off()
        finally:
            stop.set()
            keys.join(timeout=1.5)  # lets the terminal go back to normal
            if arm:
                arm.close()
        return

    voice = Voice(tts)
    fx = SoundFX()
    if name == "tts":
        voice.say("Hello! I am JetArm. This is a speaker test. Can you hear me clearly?")
    elif name == "joke":
        book = JokeBook(JOKES_FILE)
        time.sleep(3.5)  # give the online fetch a moment
        buddy = Buddy(None, voice, book, fx)
        for _ in range(3):
            buddy._tell_joke()
            time.sleep(1.0)
    elif name == "time":
        now = get_now()
        actual = period_for(now.hour)
        log.info("System clock: %s | Buddy clock (India time): %s -> period: %s",
                 datetime.now().strftime("%H:%M"), now.strftime("%Y-%m-%d %H:%M"), actual)
        for said in ("morning", "afternoon", "evening", "night"):
            log.info("  say 'good %s' -> %s", said,
                     "OK (matches the clock)" if said == actual else f"CORRECTION, it is {actual}")
        buddy = Buddy(None, voice, None, fx)
        buddy.do("time")
        time.sleep(1)
        buddy.do("greet")
        time.sleep(1)
        wrong = "afternoon" if actual != "afternoon" else "morning"
        log.info("Now a deliberately WRONG greeting: good %s", wrong)
        buddy.do(wrong)
    elif name == "intents":
        arm = make_arm(dry_run, backend)
        buddy = Buddy(arm, voice, JokeBook(JOKES_FILE), fx)
        try:
            if arm:
                arm.go_rest()
            time.sleep(3.5)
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
    ap = argparse.ArgumentParser(description="JetArm Buddy - step 1 (v4)")
    ap.add_argument("--test", choices=["match", "tts", "sfx", "joke", "time", "mic",
                                       "wave", "gesture", "crowd", "simon", "intents"], help="test one module")
    ap.add_argument("--live", action="store_true", help="really move the arm (default: dry run)")
    ap.add_argument("--backend", choices=["cli", "rclpy"], default=ARM_BACKEND,
                    help="how to send servo commands (default: %(default)s)")
    ap.add_argument("--tts", choices=["kokoro", "espeak"], default=TTS_ENGINE,
                    help="text-to-speech engine (default: %(default)s)")
    ap.add_argument("--time", metavar="HH:MM",
                    help="pretend it is this time of day (to test clock-aware greetings)")
    ap.add_argument("--verbose", action="store_true", help="show step-by-step publish logs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.time:
        set_fake_time(args.time)
        log.info("Pretend clock: it is now %s", get_now().strftime("%H:%M"))
    dry_run = not args.live
    log.info("Mode: %s, backend: %s, tts: %s",
             "DRY RUN (arm will not move)" if dry_run else "LIVE (arm WILL move)",
             args.backend, args.tts)

    if args.test:
        run_test(args.test, dry_run, args.backend, args.tts)
        return

    arm = make_arm(dry_run, args.backend)
    voice = Voice(args.tts)
    buddy = Buddy(arm, voice, JokeBook(JOKES_FILE), SoundFX())
    stop = threading.Event()
    try:
        if arm:
            arm.go_rest()
        voice.say(READY_LINE)
        if KOKORO_PRECACHE:
            voice.prewarm(fixed_phrases())
        threading.Thread(target=run_listener, args=(buddy, stop), daemon=True).start()
        key_loop(buddy, stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        power_down(arm, voice)
        if arm:
            arm.close()


if __name__ == "__main__":
    main()
