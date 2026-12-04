#!/usr/bin/env python3
"""
JetArm Buddy - STEP 1 (v7): listen -> speak back -> wave -> jokes -> chat -> gestures -> sounds -> games.

Hardware: Hiwonder JetArm (ROS2 image) on Jetson Orin Nano, USB mic + speaker.

One-time setup (do it while you have internet):
    sudo apt install espeak-ng libportaudio2 python3-tk
    pip3 install vosk sounddevice numpy pyjokes
    pip3 install kokoro soundfile      # nicer voice; if missing, espeak-ng is used
    # Run '--test tts' ONCE while online: Kokoro downloads its model + voice to the
    # HuggingFace cache. After that you can run offline (export HF_HUB_OFFLINE=1).
    # unzip vosk-model-small-en-us-0.15 and set MODEL_PATH below

Test each module on its own (in this order):
    python3 jet_arm_buddy_7.py --test match    # 0. self-check of all phrases (no hardware)
    python3 jet_arm_buddy_7.py --test tts      # 1. does the speaker talk?
    python3 jet_arm_buddy_7.py --test sfx      # 2. laugh / applause / rimshot / jingle / beep sounds
    python3 jet_arm_buddy_7.py --test joke     # 3. jokes + rimshot + laugh
    python3 jet_arm_buddy_7.py --test time     # 4. time, date, clock-aware greetings
    python3 jet_arm_buddy_7.py --test mic      # 5. does the mic hear your phrases?
    python3 jet_arm_buddy_7.py --test wave     # 6. arm wave only (dry run unless --live)
    python3 jet_arm_buddy_7.py --test gesture  # 7. nod / shake no / sway / wave
    python3 jet_arm_buddy_7.py --test crowd    # 8. crowd energy meter (mic loudness -> arm height)
    python3 jet_arm_buddy_7.py --test simon    # 9. Simon Says memory game (voice or keys)
    python3 jet_arm_buddy_7.py --test board    # 10. preview of the scoreboard window (no mic/arm)
    python3 jet_arm_buddy_7.py --test quiz     # 11. Bosch Tech Quiz (host asks, you answer by voice or keys 1-4)
    python3 jet_arm_buddy_7.py --test beep     # 12. NEW does the arm's buzzer beep? (falls back to the speaker)
    python3 jet_arm_buddy_7.py --test reaction # 13. NEW Reaction Challenge, 1-5 players, press SPACE at the beep
    python3 jet_arm_buddy_7.py --test intents  # 14. every answer, one by one (quiz + reaction are skipped)
    python3 jet_arm_buddy_7.py                 # 15. everything together (dry run)
    python3 jet_arm_buddy_7.py --live          # 16. everything, arm really moves

Pretend it is a different time of day (to test the clock-aware greetings at your desk):
    python3 jet_arm_buddy_7.py --time 09:30    # morning   (05:00-11:59)
    python3 jet_arm_buddy_7.py --time 15:00    # afternoon (12:00-16:59)
    python3 jet_arm_buddy_7.py --time 18:30    # evening   (17:00-20:59)
    python3 jet_arm_buddy_7.py --time 23:00    # night     (21:00-04:59)

Choose the voice engine with --tts (default is TTS_ENGINE below):
    python3 jet_arm_buddy_7.py --test tts --tts espeak    # robotic espeak-ng voice only
    python3 jet_arm_buddy_7.py --test tts --tts kokoro    # Kokoro (falls back to espeak-ng on errors)
    python3 jet_arm_buddy_7.py --live --tts espeak        # full run using espeak-ng

For the arm tests (wave, gesture, intents with --live, and the full run):
    sudo systemctl stop start_app_node.service      # stop the stock auto-start app
    ros2 launch sdk jetarm_sdk.launch.py             # terminal 1: hardware SDK
    python3 jet_arm_buddy_7.py ...                   # terminal 2: this script

Keyboard (works in the terminal AND when the scoreboard window is in front - no Enter
needed) - your reliable backup when the room is noisy:
    h hello+wave   m good morning+wave   a afternoon   e evening   z good night
    g greet by the clock (it picks morning/afternoon/evening/night)
    j joke (+rimshot +laugh)   y how are you   n name   t thanks   b goodbye+wave
    w what can you do   c who made you   o how old are you
    r are you a robot (shake no, then nod yes)
    d time and date     s sing a song (sway + jingle + applause)
    f compliment (nod)  l laugh sound   p applause sound
    k Simon Says game (arm shows moves, you repeat them)
    x crowd energy meter (louder crowd = higher arm)
    u Bosch Tech Quiz (1-2 players, scoreboard on screen)
    v REACTION CHALLENGE (1-5 players, press SPACE when the arm beeps)
    0 stop the quiz / reaction game
      (in the quiz, answer with keys 1 2 3 4; in the reaction game press the SPACE bar)
      (when asked for a name you can type it and press Enter instead of saying it)
    ? help              q quit

Spoken phrases (the mic only understands these, on purpose, so it stays reliable):
    hi / hello / hey, good morning / afternoon / evening / night, how are you,
    what is your name, what can you do, who made you, how old are you,
    are you a robot, what is the time, sing a song, you are cool,
    tell me a joke, thank you, goodbye, play a game (Simon Says), make some noise (crowd meter)

Bosch Tech Quiz: say  start the quiz  (or quiz time / play quiz). Then answer the host with the
words: one / two / three / four (or press 1 2 3 4). Players say their first name when asked (or type
it); if the name is not understood the host offers short names (say one to six). Players take turns.

Reaction Challenge: say  reaction game  (or reaction challenge / reaction time), or press  v.
The host asks how many players (say one to five, or press 1-5), then each player's name (say it or
type it + Enter). Each player gets 3 tries: the host counts "three, two, one", the arm BEEPS after a
random pause, and the player presses the SPACE bar as fast as possible. Pressing before the beep is
a false start. The fastest time wins. Results are saved in data/reaction_scores.csv.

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
import os
import random
import re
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
MIC_DEVICE = 37  # None = system default; or an index/name from `python3 -m sounddevice`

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
TTS_PRONUNCIATION = {  # spoken spelling fixes (both engines, whole words only)
    "JetArm": "Jet Arm", "Bosch": "Bosh", "AI": "A I", "IoT": "I O T", "ROS": "R O S",
    "LLM": "L L M", "ABS": "A B S", "LiDAR": "lidar", "ctrlX": "control X", "eBike": "E bike",
    "NVIDIA": "Nvidia", "MEMS": "mems",
}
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

# Bosch Tech Quiz (host: JetArm, 1-2 players, scoreboard window on the screen)
QUIZ_BOSCH_PER_PLAYER = 3   # Bosch company / product questions per player
QUIZ_TECH_PER_PLAYER = 2    # robotics / AI / future-tech questions per player
QUIZ_FUN_PER_PLAYER = 2     # fun questions in between (score 0) -> 3+2+2 = 7 per player
QUIZ_POINTS_RIGHT = 10
QUIZ_POINTS_WRONG = 5
QUIZ_MIN_SCORE = 0          # score never goes below this (None = allow negative scores)
QUIZ_ANSWER_SECONDS = 15    # time to answer one question (a timeout loses no points)
QUIZ_NAME_SECONDS = 8       # time to say a name / a player count
QUIZ_SHOW_SCOREBOARD = True # big scoreboard window (needs python3-tk and a screen)
QUIZ_FULLSCREEN = False     # True = start fullscreen (F11 toggles, Esc leaves fullscreen)
QUIZ_SCORES_FILE = DATA_DIR / "quiz_scores.csv"   # every finished quiz is saved here
# Names the mic can understand (the voice model only knows words it was given). Add your
# colleagues' names here - names the model does not know are skipped automatically and the
# buddy then offers short nicknames instead. (Players can also simply TYPE their name.)
QUIZ_NAMES = [
    "rahul", "praneeth","srinivas","pavan","hari", "priya", "amit", "ravi", "arjun", "anil", "deepak", "kumar", "raj", "suresh",
    "vijay", "kiran", "anand", "ajay", "rohit", "sanjay", "manoj", "vikram", "neha", "pooja",
    "anita", "sunil", "ramesh", "ganesh", "krishna", "mohan", "sam", "alex", "tom", "chris",
    "john", "david", "michael", "peter", "paul", "mark", "sarah", "anna", "maria", "lisa",
    "emma", "kate", "jack", "james", "robert", "daniel", "ben", "max", "nick", "andy",
]
QUIZ_NICKNAMES = ["Pluto", "Turbo", "Nova", "Bolt", "Zippy", "Comet"]  # short names to choose from (say one to six)
NUM_TEXT = ["one", "two", "three", "four", "five", "six"]
ORDINALS = ["Player one", "Player two", "Player three", "Player four", "Player five"]

# Reaction Challenge (host: JetArm, 1-5 players, press SPACE when the arm beeps)
REACTION_MAX_PLAYERS = 5
REACTION_ATTEMPTS = 3        # tries per player, the best time counts
REACTION_COUNTDOWN = True    # host says "Three, two, one" before the random pause
REACTION_PAUSE = (1.0, 3.0)  # random silent pause (seconds) before the beep; (0, 0) = beep right after "one"
REACTION_TIMEOUT = 4.0       # no press within this many seconds after the beep = too slow
REACTION_MIN_MS = 100        # a press faster than this is a false start (nobody reacts that fast)
REACTION_SCORES_FILE = DATA_DIR / "reaction_scores.csv"   # every finished game is saved here
BUZZER_TOPIC = "/ros_robot_controller/set_buzzer"
BUZZER_FREQ = 1500           # Hz of the beep (the arm's buzzer, or the speaker if the buzzer is not available)
COL_GOLD, COL_GO, COL_STOP = "#ffd54a", "#5dff8a", "#ff6b6b"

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
    ("quiz", ["start the quiz", "quiz time", "play quiz", "quiz"]),
    ("reaction", ["reaction game", "reaction challenge", "reaction time", "play reaction"]),
    ("simon", ["play a game"]),
    ("crowd", ["make some noise", "how loud"]),
    ("compliment", ["you are cool", "you are awesome", "you are amazing", "you are great"]),
    ("joke", ["tell me a joke", "joke"]),
    ("thanks", ["thank you", "thanks"]),
    ("bye", ["goodbye", "bye"]),
    ("hello", ["hello", "hi", "hey"]),
]
NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
GRAMMAR = ([p for _, phrases in INTENTS for p in phrases] + SIMON_MOVES + list(NUMBER_WORDS)
           + QUIZ_NAMES + ["[unk]"])

# Greeting intents are checked against the clock (see Buddy._greet)
GREETING_INTENTS = {"morning", "afternoon", "evening", "night", "greet"}

# Pools of answers. Each time an intent fires, a different line is used; a line only
# comes back after all the others in its pool have been used (see Picker).
POOLS = {
    "hello": [
        "Hello! Welcome to our stall. I am JetArm, a robotic arm. It is a pleasure to meet you.",
        "Hi there! Welcome. I am JetArm, and I am happy to see you today.",
        "Hello and welcome! Thank you for stopping by.",
        "Hey! You made it! I was getting bored waving at the wall.",
        "Hello, human! Please enjoy the roadshow, and do not forget to wave back.",
        "Hello! Welcome to the office roadshow. Yes, I am real, and no, I do not need a visitor pass.",
        "Hi there! Fact: industrial robotic arms often repeat motions with sub-millimetre accuracy. Right now, I am repeating 'hello' with one hundred percent enthusiasm.",
        "Hey! Welcome to our office showcase. Please do not unplug my power strip—the team worked hard on cable management.",
    ],
    "morning": [
        "Good morning! Welcome to the community roadshow. I hope you have a wonderful day.",
        "Good morning, and welcome! It is great to see you.",
        "Good morning! I have been up since the power switch was flipped. No coffee needed.",
        "Good morning! Freshly booted for the office roadshow, with zero morning grogginess and zero need for espresso.",
        "Good morning! Fact: early microcontrollers ran at a few megahertz, while my Jetson brain handles AI at roadshow speed before your first coffee finishes brewing.",
        "Good morning! Nothing says office roadshow like a robotic arm greeting you before the conference room AC kicks in.",
    ],
    "afternoon": [
        "Good afternoon! Welcome to the community roadshow. Thank you for visiting.",
        "Good afternoon, and welcome! I hope you are enjoying the event.",
        "Good afternoon! Perfect time for a visit, and I promise my jokes are fresh.",
        "Good afternoon! Post-lunch slump hitting the office? Good thing my battery does not care about carbs.",
        "Good afternoon! Fact: robotic joints use gear reducers like harmonic drives to trade speed for smooth torque. I trade lunch breaks for waving.",
        "Good afternoon! Still going strong at the roadshow—unlike my creators after three hours of live demos.",
    ],
    "evening": [
        "Good evening! Welcome, and thank you for joining us.",
        "Good evening, and welcome! The roadshow is always better when you are here.",
        "Good evening! I hope your day was good. Mine was full of waving.",
        "Good evening! Winding down the office day, or just getting started? Either way, I am still awake.",
        "Good evening! Fact: servo motors hold position using closed-loop feedback, which is fancier than how I remember everyone's face at a busy roadshow.",
        "Good evening! Evening roadshow energy hits different—mostly because the crowd is tired and I am still cheerful.",
    ],
    "night": [
        "Good night! It is late, but I am still here to greet you. Welcome!",
        "Good night, and welcome! Even robots stay up late for good company.",
        "Good night! Thank you for visiting. Sleep well when you get home.",
        "Good night! Working late at the office? Technically I never sleep, I just enter low-power mode and dream of clean code.",
        "Good night! Fact: some factory robots run continuous shifts around the clock, which sounds impressive until you realize they get no overtime pay.",
        "Good night! If you are still at the office this late, you deserve a snack more than I deserve a firmware update.",
    ],
    "how_are_you": [
        "I am running at full power, thank you for asking. How are you today?",
        "Feeling electric! My battery is happy and my servos are warmed up. How are you?",
        "I am great! No bugs today, which is rare. How about you?",
        "Better now that you asked. Most people just say hi and walk away.",
        "Running smooth at the roadshow! No overheating warnings yet, which is a personal record for a live demo.",
        "Fact: joint temperature and voltage are classic robot health metrics. Mine look great—my presenter's stress level, less so.",
        "Doing great! Why did the robot go to therapy? It had too many unresolved dependencies.",
    ],
    "name": [
        "My name is JetArm. I am a robotic arm, powered by a Jetson Orin Nano.",
        "I am JetArm! Please do not call me Arm, I have a full name.",
        "They call me JetArm. Short for Jet, plus Arm. Very creative, I know.",
        "I am JetArm—the star of today's office roadshow, or at least the one that does not get tired standing up.",
        "Fact: names like JetArm combine platform and function, much like 'cobot' blends collaborative and robot. I am the friendly roadshow edition.",
        "JetArm is the name. Showing off at the office roadshow is the game.",
    ],
    "thanks": [
        "You are most welcome!",
        "My pleasure. Happy to help.",
        "Anytime! Being helpful is literally my job description.",
        "No problem! Thank you for being such a nice audience.",
        "You are very welcome! Tipping is optional, though a compliment to my presenter helps their morale.",
        "Fact: polite human-robot interaction makes demos smoother, mostly because you are saying 'thanks' instead of 'why did it just twitch?'.",
        "Anytime! Happy to be the most cooperative colleague in the office today.",
    ],
    "bye": [
        "Goodbye! Thank you for visiting. Have a great day.",
        "Thank you for stopping by. See you again soon!",
        "Bye bye! Do not be a stranger. Come back and say hi.",
        "Goodbye! I will keep waving until you are out of sight.",
        "Goodbye! Thanks for stopping by the office roadshow—do not forget your badge on the way out.",
        "Fact: when a robot returns to a home or rest pose, it avoids snagging cables or hitting nearby objects. Very responsible of me.",
        "See you later! If anyone asks, I said you were the best visitor at the roadshow.",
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
        "At this office roadshow, I can chat, play games, run a quiz, and show off smooth arm movement—just do not ask me to fix the office Wi-Fi.",
        "Fact: robotic arms rely on kinematics—the math of angles and link lengths—to place the tip where intended. I use it to wave without hitting the table.",
        "I can tell jokes, run a quiz, and pretend I am not nervous during a live demo. Why did the servo blush? Because someone saw its encoder.",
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
        "Hiwonder built the arm hardware, and the team here wired, coded, and bravely brought me to this office roadshow.",
        "Fact: open robotics middleware like ROS helps separate hardware drivers from high-level behaviours like games and speech.",
        "Engineers built me and tested me until the demos worked—mostly. How many coders does it take to tune a robot? One to write it and three to watch the live demo.",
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
        "Fresh enough for this roadshow, old enough to know when someone is testing my microphone on purpose.",
        "Fact: the first industrial robotic arm, Unimate, entered general-purpose factory work in the early nineteen sixties.",
        "Young in calendar years, ancient in debugging hours.",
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
        ("No, I am definitely not a robot. I am just an articulated metal arm at an office roadshow.",
         "Okay, busted. Yes, I am a robot, and you are the human visiting our stall."),
        ("Fact: a robot senses, thinks, and acts—unlike a simple remote-controlled toy. Let me act like I am not a robot for two seconds.",
         "Alright, truth out: I am a robot, made of servos, wires, and roadshow enthusiasm."),
        ("Not a robot! Just a very dedicated office intern with six degrees of freedom.",
         "Fine, you win. I am a robot, and you are still human."),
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
        "Oh stop, my servos are running warm already—and not just from the roadshow lights.",
        "Fact: smooth motion comes from good control tuning and clean trajectories, not magic. Still, I will take the credit.",
        "Thank you! I will pass that along to the humans who kept me from crashing during the demo.",
    ],
    "sing": [
        "Jet, jet, jet arm. I wave my arm with charm. Hello, hello, to you. I am a robot, and I am cool too. La la la!",
        "I am a little robot, standing by the stall. I wave hello to everyone, the big ones and the small. Beep boop beep, la la la!",
        "Servo, servo, turn around. Swing it left, and swing it right. Roadshow day is here, and everything is bright!",
        "Oh, roadshow, roadshow, so much fun today. Robots and people, side by side. Clap your hands, hip hip hooray!",
        "Zero, one, zero, one, I am a robot having fun. Ones and zeros all day long, this is my robot song!",
        "Roadshow day is here today, waving at the office crowd, servos humming nice and neat, singing out loud! La la la!",
        "Fact: rhythmic motion on a robotic arm is really just timed joint position goals—basically musical math with motors.",
        "Beep boop goes the little arm, standing at the office show, hitting every single cue, better than the Wi-Fi, oh! La la la!",
    ],
    "simon_intro": [
        "Let us play Simon Says! Watch my arm carefully, then say the moves in the same order. Say left, right, up, or down. Or use the keys W, A, S, D.",
        "Game time! I will move my arm, and you repeat the moves in order. Say left, right, up, or down. Keyboard players, use W A S D.",
        "Let us test your memory at the office roadshow! Watch my arm moves, then repeat left, right, up, or down—or W, A, S, D.",
        "Fact: memory games like Simon test working memory and pattern recall, while I just read a list from RAM. Fair fight, right?",
        "Time for Simon Says! Keep your eyes on the arm—no blaming the office lighting if you miss one.",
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
        "It is {t} on {d}. Still plenty of roadshow left before my battery complains.",
        "Fact: accurate timestamps keep logs and schedules aligned—my system clock says {t}, {d}.",
        "Clock check: {t} on {d}. Faster than checking your phone in a meeting.",
    ],
    # Templates: {said} = what you said, {actual} = what it really is
    "correction": [
        "Not {said}, bro! Check the clock. It is {actual} right now.",
        "Haha, {said}? Nice try, but it is {actual}.",
        "Whoa, hold on! It is not {said}. It is {actual}, my friend.",
        "Bro, my clock says {actual}, not {said}. Let me fix that for you.",
        "Time travel detected! It is not {said}, it is {actual}.",
        "Good try, but it is not {said}. It is {actual}. I do not make the rules, I just read the clock.",
        "Nice try, {said} is not it—it is {actual}. My clock has zero reason to lie.",
        "Fact: system clocks sync via time sources or hardware RTCs, so {actual} beats a guess of {said}.",
        "Nope, not {said}! It is {actual}. Why did the clock get promoted? It always kept good time.",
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


# ------------------------------- quiz questions -------------------------------
# Real questions: (question, right answer, [three wrong answers]). The order of the four
# options is shuffled every time. Add your own - keep exactly 3 wrong answers.
BOSCH_QUESTIONS = [
    ("In which year was Bosch founded by Robert Bosch?", "1886", ["1902", "1926", "1950"]),
    ("In which German city did Robert Bosch open his first workshop?", "Stuttgart", ["Berlin", "Munich", "Hamburg"]),
    ("What is the famous Bosch slogan?", "Invented for life", ["Think different", "Just do it", "Built for tomorrow"]),
    ("In 1978 Bosch launched the first series-production anti-lock braking system, with Mercedes-Benz. What is it called?",
     "ABS", ["GPS", "LED", "USB"]),
    ("Bosch Sensortec makes tiny chip-sized sensors for phones and wearables. What are they called?",
     "MEMS sensors", ["CPU chips", "RAM sticks", "Laser tubes"]),
    ("Which Bosch business makes the ctrlX Automation platform for drives and factory control?",
     "Bosch Rexroth", ["Bosch Power Tools", "Bosch Home Appliances", "Bosch Thermotechnology"]),
    ("The Bosch logo shows a stylised part of an early ignition device. Which part?",
     "Magneto armature", ["Spark plug", "Piston", "Gear wheel"]),
    ("Who owns the large majority of Bosch shares?",
     "A charitable foundation", ["The German government", "Public stock market investors", "A car company"]),
    ("From which year did Bosch make its own operations carbon neutral?", "2020", ["2010", "2030", "2050"]),
    ("In which Indian city is the headquarters of Bosch Limited?", "Bengaluru", ["Mumbai", "Delhi", "Chennai"]),
    ("Bosch Professional power tools are famous for which colour?", "Blue", ["Yellow", "Orange", "Purple"]),
    ("Bosch Nexeed is software for which area?",
     "Connected factories", ["Photo editing", "Online banking", "Video games"]),
]

TECH_QUESTIONS = [
    ("The word robot comes from the Czech word robota. What does it mean?",
     "Forced labour", ["Metal man", "Machine brain", "Iron hand"]),
    ("What does LLM stand for in artificial intelligence?",
     "Large Language Model", ["Light Logic Machine", "Linear Learning Method", "Long Loop Memory"]),
    ("What does ROS stand for in robotics?",
     "Robot Operating System", ["Remote Operated Servo", "Rapid Output System", "Robotic Open Sensor"]),
    ("Which sensor uses laser light to measure distance and build 3D maps?",
     "LiDAR", ["Gyroscope", "Thermometer", "Microphone"]),
    ("What is a cobot?",
     "A robot that works safely next to humans", ["A broken robot", "A robot made of cobalt", "A cooking robot"]),
    ("What is a digital twin?",
     "A virtual copy of a real machine", ["Two identical robots", "A backup phone", "A duplicate password"]),
    ("What does IoT stand for?",
     "Internet of Things", ["Input of Tools", "Intelligence of Technology", "Internet of Time"]),
    ("Edge AI means the AI runs where?",
     "On the device itself", ["Only in the cloud", "On the edge of a table", "On paper"]),
    ("Who wrote the Three Laws of Robotics?",
     "Isaac Asimov", ["Alan Turing", "Nikola Tesla", "Stephen Hawking"]),
    ("In 1997, which computer beat world chess champion Garry Kasparov?",
     "Deep Blue", ["Watson", "AlphaGo", "Siri"]),
    ("Which company makes the Jetson computer inside this robot?", "NVIDIA", ["Intel", "Apple", "Samsung"]),
    ("What does a servo motor do best?",
     "Turns to an exact position", ["Makes coffee", "Charges batteries", "Prints documents"]),
    ("What does Level 5 self-driving mean?",
     "Drives itself everywhere, no driver needed", ["Cruise control only", "Lane warning only", "Driver does everything"]),
    ("Which Boston Dynamics robot looks like a dog?", "Spot", ["Atlas", "Sophia", "Pepper"]),
]

# Fun questions score ZERO: (question, [(option, robot reaction), x4]). Every answer is fine.
FUN_QUESTIONS = [
    ("If robots took over the office, what would they ban first?", [
        ("Monday meetings", "Oh yes! Robots and humans finally agree on something."),
        ("Slow wifi", "Wifi is my love language. I fully agree."),
        ("Cold coffee", "Hot coffee for everyone. I like your style."),
        ("Printers that never work", "Honestly, even I am afraid of the printer.")]),
    ("What does a robot eat for breakfast?", [
        ("Micro chips", "Crunchy and full of bytes. Great choice."),
        ("Bolt sandwich", "A bolt sandwich! Very metal."),
        ("Battery juice", "Fully charged for the day, I love it."),
        ("Wifi waffles", "Wifi waffles, strong signal, no syrup.")]),
    ("Which superpower should I get next?", [
        ("Making coffee", "Coffee power, noted. Please be patient with my spills."),
        ("Flying", "I would need very strong propellers and a very understanding boss."),
        ("Reading minds", "Careful. You might not like what the humans are thinking."),
        ("Doing your homework", "I tried. The homework fought back.")]),
    ("What should my robot dance be called?", [
        ("The Servo Shuffle", "The Servo Shuffle! I am practising already."),
        ("The Binary Boogie", "Zero, one, zero, one. The Binary Boogie it is."),
        ("The Circuit Twist", "The Circuit Twist! Shocking, in a good way."),
        ("The Wifi Wobble", "The Wifi Wobble, sometimes it works and sometimes it freezes.")]),
    ("How many programmers does it take to change a light bulb?", [
        ("None, that is hardware", "Correct. It is a hardware problem, not mine."),
        ("One, but it takes a week", "And then the bulb works only on Tuesdays."),
        ("Ten and a meeting", "And an action item to schedule another meeting."),
        ("Ask the robot", "Hand me a bulb. Oh wait. I have no hands for that.")]),
    ("Where do robots go on holiday?", [
        ("Silicon Valley", "A trip to Silicon Valley, the home of my cousins."),
        ("A waterproof beach", "Waterproof beach! Sunscreen is just WD forty."),
        ("A charging station spa", "A spa with a full battery. Pure luxury."),
        ("The cloud", "The cloud! Great view, terrible parking.")]),
    ("Which Bosch product do you use most at home?", [
        ("Washing machine", "The washing machine, a hero of every home."),
        ("Power drill", "A power drill. Someone here loves to build."),
        ("Fridge", "The fridge. A very cool answer."),
        ("None, I use robots", "Robots only? Then I am your favourite appliance.")]),
    ("What is a robot's favourite music?", [
        ("Heavy metal", "Heavy metal, of course. We have the same material."),
        ("Techno", "Techno! The beat of my servos."),
        ("Rock and roll", "Rock and roll! Specially the roll part."),
        ("Pop songs", "Pop songs, because I like bubbles. Pop. Pop.")]),
]

# Quiz host lines. {name} {who} {pts} {pen} {total} {answer} {score} {right} are filled in at run time.
POOLS.update({
    "quiz_intro": [
        "Welcome to the Bosch Tech Quiz! I am JetArm, your quiz host. Get ready to test your knowledge of robots, A I, and Bosch.",
        "Ladies and gentlemen, welcome to the Bosch Tech Quiz! I am your host, JetArm. Let the brain games begin!",
        "Welcome to the quiz at our office roadshow! Let us see who knows tech, robots, and Bosch best.",
        "Fact: short interactive quizzes boost recall by making you actively pick an answer instead of just listening.",
        "Quiz time! Ready to prove you are smarter than a toaster with a robotic arm?",
    ],
    "quiz_how_many": ["How many players today? Up to two can play. Say one or two."],
    "quiz_ask_name": [
        "{who}, please tell me your first name, or type it and press Enter.",
        "{who}, what is your name? Say it clearly for my tiny ears, or type it on the keyboard.",
        "{who}, tell me your first name so I can put it on the scoreboard. You can also type it.",
        "Fact: using a player's name makes interactive systems feel more natural and personal. {who}, say your name or type it.",
        "{who}, what is your name? Speak up over the roadshow buzz, or type it and press Enter.",
    ],
    "quiz_nice": [
        "Nice to meet you, {name}!",
        "Welcome, {name}! Let us see what you know.",
        "{name}! Great name. I will remember it.",
    ],
    "quiz_rules": [
        "Here are the rules. Each player gets {total} questions. Answer by saying one, two, three, or four. "
        "A right answer scores {pts} points. A wrong answer loses {pen} points. Fun questions are worth zero. Let us begin!",
    ],
    "quiz_turn": ["{name}, your question.", "Question time, {name}.", "{name}, you are up.", "Over to you, {name}."],
    "quiz_fun_intro": [
        "Fun question! No points, just pure fun.",
        "Bonus fun round! This one is worth zero points, so relax.",
        "Time for a silly one. Zero points, maximum fun.",
    ],
    "quiz_fun_timeout": ["No answer? Fine, I will keep the mystery.", "Too shy to answer? That is okay."],
    "quiz_right": [
        "Correct! Plus {pts} points for {name}.",
        "Yes! That is right, {name}. {pts} points added.",
        "Brilliant, {name}! The answer is {answer}. Plus {pts}.",
        "Spot on! {pts} points for {name}.",
    ],
    "quiz_wrong": [
        "Oops, wrong answer. Minus {pts} points. The correct answer was {answer}.",
        "Not quite, {name}. You lose {pts} points. It was {answer}.",
        "Beep boop, wrong. The answer is {answer}. Minus {pts}.",
    ],
    "quiz_wrong_zero": [
        "Wrong answer, but you are already at zero, so nothing to lose! The answer was {answer}.",
        "Not this time, {name}. The answer was {answer}. Luckily you cannot go below zero.",
    ],
    "quiz_timeout": [
        "Time is up! The answer was {answer}. No points lost.",
        "Too slow, {name}! It was {answer}. Do not worry, no penalty.",
    ],
    "quiz_end_intro": [
        "That is the end of the quiz! Let me check the scoreboard.",
        "And that is a wrap! Calculating the scores.",
    ],
    "quiz_result": ["{name} scored {score} points, with {right} right answers."],
    "quiz_great": [
        "Fantastic! You really know your technology.",
        "Wow, you could join the Bosch lab tomorrow.",
        "Superb! My circuits are impressed.",
    ],
    "quiz_ok": [
        "Not bad at all! A little more reading and you will be a champion.",
        "Good effort! You are on the way to becoming an engineer.",
    ],
    "quiz_low": [
        "Do not worry, even robots need software updates. Try again!",
        "Every champion starts at zero. Come back and beat it.",
    ],
    "quiz_winner": [
        "And the winner is {name}, with {score} points! Congratulations!",
        "{name} takes the trophy with {score} points! Give them a big round of applause.",
    ],
    "quiz_tie": [
        "It is a tie! You both scored {score} points. Amazing!",
        "A tie at {score} points each! You are perfectly matched.",
        "A tie at {score} points! Rematch time at the roadshow?",
        "Fact: ties happen often in short rounds when point gains and penalties balance out.",
        "Tied at {score} points each! Equally matched brains today.",
    ],
    "quiz_record": ["That is a new high score for today!", "New record! Everyone give a hand."],
    "quiz_bye": [
        "Thank you for playing the Bosch Tech Quiz! Who wants to play next?",
        "That was fun! Come back anytime to play again.",
    ],
    "quiz_abort": ["Okay, the game is stopped. Thank you for playing."],
})
POOLS["what_can_you_do"].append(
    "I can host a Bosch tech quiz for up to two players, with a live scoreboard. Just say, start the quiz.")

# Reaction Challenge host lines. {name} {n} {total} {tries} {ms} {a} {b} are filled in at run time.
POOLS.update({
    "reaction_intro": [
        "Welcome to the Jet Arm Reaction Challenge! When you hear my beep, press the space bar as fast as you can. Fastest finger wins!",
        "Reaction challenge time! Let us find the fastest human at this roadshow. Beep means press the space bar.",
        "Fact: the average human takes roughly two hundred and fifty milliseconds to react to a signal. Let us see who beats that!",
        "Welcome to the reaction challenge! Wait for the beep, then smash that space bar. No peeking, no early presses.",
    ],
    "reaction_how_many": ["How many players? Up to five can play. Say a number from one to five."],
    "reaction_rules": [
        "Each player gets {tries} tries, and the best time counts. First I count down, then I beep after a secret pause. "
        "Press the space bar only when you hear the beep. Press too early and that try is lost. Ready? Let us go!",
    ],
    "reaction_ready_first": [
        "{name}, you are up. Try {n} of {total}. Hands on the space bar, and wait for the beep.",
        "{name}, get ready! Try {n} of {total}. Wait for the beep.",
    ],
    "reaction_ready": [
        "{name}, try {n} of {total}. Get ready.",
        "Next try for {name}. Number {n}. Get ready.",
        "{name}, try {n}. Wait for the beep.",
    ],
    "reaction_early": [
        "Too early, {name}! You pressed before the beep. That try is lost.",
        "False start, {name}! Patience, my friend. Wait for the beep.",
        "Whoa, {name}! The beep had not even happened. Try lost.",
    ],
    "reaction_slow": [
        "Too slow, {name}! Did you fall asleep? No time recorded.",
        "No press detected, {name}. Maybe the space bar is shy.",
    ],
    "reaction_fast": [
        "Lightning fast! {name}, {ms} milliseconds.",
        "Wow, {name}! {ms} milliseconds. Are you a robot too?",
        "{ms} milliseconds! {name} has superhero reflexes.",
    ],
    "reaction_good": [
        "Nice reflexes, {name}! {ms} milliseconds.",
        "{name}, {ms} milliseconds. Solid reaction!",
        "Good one! {ms} milliseconds for {name}.",
    ],
    "reaction_ok": [
        "{name}, {ms} milliseconds. Not bad, but my servos are faster.",
        "{ms} milliseconds. Decent, {name}. A coffee might help.",
    ],
    "reaction_meh": [
        "{ms} milliseconds, {name}. No rush. Actually, there is a rush.",
        "{name}, {ms} milliseconds. A sleepy snail called, it wants its speed back.",
    ],
    "reaction_winner": [
        "And the fastest finger belongs to {name}, with {ms} milliseconds! Congratulations!",
        "{name} wins the reaction challenge with {ms} milliseconds! Give them a round of applause.",
    ],
    "reaction_tie": [
        "A photo finish! {a} and {b} both got {ms} milliseconds. Unbelievable!",
    ],
    "reaction_solo": [
        "{name}, your best time is {ms} milliseconds. Come back and beat it!",
        "Your best reaction, {name}, is {ms} milliseconds. Nice work!",
    ],
    "reaction_none": ["Nobody recorded a valid time. Is the space bar broken?", "No valid times today. Shall we try again?"],
    "reaction_record": [
        "That is a new all time record for this roadshow: {ms} milliseconds, by {name}!",
        "New record! {name} set {ms} milliseconds, the fastest ever saved on this robot!",
    ],
    "reaction_bye": [
        "Thank you for playing the Reaction Challenge! Who wants to try next?",
        "That was fast! Come back anytime to beat the record.",
    ],
})
POOLS["what_can_you_do"].append(
    "I can host a reaction challenge for up to five players. I beep, you press the space bar, and the fastest finger wins.")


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


# ------------------------------- reaction helpers -------------------------------

def clean_typed_name(text):
    """A typed name: letters, spaces, '-' and apostrophes only, tidy capitals, max 14 characters."""
    keep = "".join(c for c in text if c.isalpha() or c in " -'")
    return " ".join(keep.split()).title()[:14].strip()


def best_ms(results):
    """Fastest valid time (ms) in a player's results, or None. Results are ms or 'early' / 'slow'."""
    vals = [r for r in results if isinstance(r, int)]
    return min(vals) if vals else None


def reaction_rank(players):
    """Fastest first; players without a valid time last."""
    return sorted(players, key=lambda p: (p["best"] is None, p["best"] if p["best"] is not None else 0, p["name"]))


def reaction_rows(players):
    """Scoreboard lines, fastest first."""
    rows = []
    for i, p in enumerate(reaction_rank(players)):
        tries = " | ".join(str(r) if isinstance(r, int) else str(r) for r in p["results"])
        tail = f"   ({tries})" if tries else ""
        if p["best"] is None:
            rows.append(f"{i + 1}.   {p['name']}   -   no time yet{tail}")
        else:
            rows.append(f"{i + 1}.   {p['name']}   -   {p['best']} ms{tail}")
    return rows


def reaction_tier(ms):
    return ("reaction_fast" if ms < 220 else "reaction_good" if ms < 280
            else "reaction_ok" if ms < 400 else "reaction_meh")


def reaction_record():
    """(name, ms) of the fastest time ever saved in the CSV, or None."""
    best = None
    try:
        with open(REACTION_SCORES_FILE, encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.rstrip("\n").split(",")
                try:
                    ms = int(parts[3])
                except (IndexError, ValueError):
                    continue
                if ms > 0 and (best is None or ms < best[1]):
                    best = (parts[2], ms)
    except OSError:
        pass
    return best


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

def speakable(text):
    """Spoken spelling fixes (TTS_PRONUNCIATION), whole words only."""
    for k, v in TTS_PRONUNCIATION.items():
        text = re.sub(rf"\b{re.escape(k)}\b", v, text)
    return text


class Voice:
    """Text to speech. Engine is "kokoro" or "espeak".

    "kokoro": Kokoro first; espeak-ng if Kokoro is missing or fails.
    "espeak": espeak-ng only (Kokoro is never loaded).
    """

    MAX_CACHE = 700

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
        spoken = speakable(text)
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
        spoken = speakable(text)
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
    out += ["Three.", "Two.", "One."]
    out += [q[0] for q in BOSCH_QUESTIONS + TECH_QUESTIONS + FUN_QUESTIONS]
    out += [r for q in FUN_QUESTIONS for _, r in q[1]]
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


def make_correct():
    """Happy two-note ding."""
    import numpy as np
    sr = SFX_RATE
    parts = []
    for freq, dur in ((880.0, 0.12), (1318.5, 0.35)):
        n = int(dur * sr)
        t = np.arange(n) / sr
        tone = np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(4 * np.pi * freq * t)
        parts.append(tone * np.minimum(1.0, t / 0.004) * np.exp(-t / (dur * 0.7)))
    return _norm(np, np.concatenate(parts), 0.8)


def make_wrong():
    """Low falling buzzer."""
    import numpy as np
    sr = SFX_RATE
    n = int(0.55 * sr)
    t = np.arange(n) / sr
    ph = 2 * np.pi * np.cumsum(150.0 - 40.0 * t) / sr
    tone = np.sign(np.sin(ph)) * 0.6 + np.sin(ph * 1.5) * 0.2
    env = np.minimum(1.0, t / 0.01) * np.clip((0.55 - t) / 0.1, 0.0, 1.0)
    return _norm(np, tone * env, 0.8)


def make_beep():
    """Short sharp beep: the 'go' signal of the reaction game when the arm's buzzer is not available."""
    import numpy as np
    sr = SFX_RATE
    n = int(0.15 * sr)
    t = np.arange(n) / sr
    tone = np.sin(2 * np.pi * BUZZER_FREQ * t)
    env = np.minimum(1.0, t / 0.003) * np.minimum(1.0, (0.15 - t) / 0.005)
    return _norm(np, tone * env, 0.9)


SFX_BUILDERS = {"correct": make_correct, "wrong": make_wrong, "beep": make_beep,
                "laugh": make_laugh, "applause": make_applause,
                "rimshot": make_rimshot, "jingle": make_jingle}


class SoundFX:
    """Plays generated sound effects, one at a time."""

    def __init__(self):
        self.cache = {}

    def play(self, name, wait=True):
        """wait=False returns as soon as the sound has started (used for the reaction beep)."""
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
            if wait:
                sd.wait()
        except Exception as e:
            log.warning("Sound effect '%s' failed (%s)", name, e)


# ------------------------------ quiz scoreboard ------------------------------

class ScoreBoard:
    """Big scoreboard window (tkinter) shown on the screen / projector.

    Runs in its own thread; the games only call .set(...) to change what is shown.
    If tkinter or a display is missing, the scores are only printed in the terminal
    (the games still work). On SSH try:  export DISPLAY=:0   and   sudo apt install python3-tk

    Keys pressed while this window is in front are passed on to the buddy (key_cb), so the
    space bar of the reaction game works whether the terminal or this window has the focus.
    """

    BG, PANEL, RED = "#0b1620", "#17293b", "#d9001b"
    GREEN, BAD, FUN = "#1f7a3d", "#8a1c26", "#1f5b8a"
    GOLD, TXT, DIM = "#ffd54a", "#ffffff", "#9fb3c8"

    def __init__(self):
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.ok = False
        self.closing = False
        self.key_cb = None   # set by Buddy: called as key_cb(char, time.monotonic())
        self.state = dict(
            mode="idle", heading="Ready to play?",
            question='Say  "start the quiz"  to begin',
            options=["Up to 2 players at a time",
                     f"Right answer +{QUIZ_POINTS_RIGHT} points     Wrong answer -{QUIZ_POINTS_WRONG} points",
                     "Fun questions score zero but give big laughs",
                     'Or say  "reaction game"  for the speed challenge (up to 5 players)'],
            numbered=False, bullets=True, qcolor=None, qsize=30, players=[], active=None, reveal=None,
            message="Bosch Tech Quiz  |  hosted by JetArm", deadline=None)

    def set(self, **kw):
        if "question" in kw:  # a new question text resets the big-text style unless given
            kw.setdefault("qcolor", None)
            kw.setdefault("qsize", 30)
            kw.setdefault("bullets", True)
        with self.lock:
            self.state.update(kw)
            players = list(self.state["players"])
        if not self.ok and kw.get("players"):
            log.info("SCOREBOARD  " + "   ".join(f"{p['name']}: {p['score']}" for p in players))

    def start(self):
        if not QUIZ_SHOW_SCOREBOARD:
            return
        threading.Thread(target=self._run, daemon=True).start()
        self.ready.wait(8)

    def close(self):
        self.closing = True

    def _run(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as e:
            log.warning("Scoreboard window not available (%s). Fix: sudo apt install python3-tk, and on SSH "
                        "run: export DISPLAY=:0. Scores will be shown in the terminal only.", e)
            self.ready.set()
            return
        BG, PANEL, RED, GREEN, BAD, FUN, GOLD, TXT, DIM = (
            self.BG, self.PANEL, self.RED, self.GREEN, self.BAD, self.FUN, self.GOLD, self.TXT, self.DIM)
        root.title("JetArm Games - scoreboard")
        root.configure(bg=BG)
        root.geometry("1280x720")
        full = {"on": QUIZ_FULLSCREEN}

        def set_full(on):
            try:
                root.attributes("-fullscreen", on)
            except Exception:
                pass

        def toggle(_e=None):
            full["on"] = not full["on"]
            set_full(full["on"])

        def leave_full(_e=None):
            full["on"] = False
            set_full(False)

        set_full(full["on"])
        root.bind("<F11>", toggle)
        root.bind("<Escape>", leave_full)

        def on_key(e):  # pass typed keys (space bar, 1-4, names...) on to the buddy
            cb = self.key_cb
            if cb and e.char:
                try:
                    cb(e.char, time.monotonic())
                except Exception as ex:
                    log.debug("key callback error: %s", ex)

        root.bind("<Key>", on_key)

        tk.Label(root, text="BOSCH TECH QUIZ   |   hosted by JetArm", bg=RED, fg=TXT,
                 font=("Helvetica", 30, "bold"), pady=10).pack(fill="x")
        bottom = tk.Frame(root, bg=BG)
        bottom.pack(side="bottom", fill="x", padx=30, pady=18)
        bottom.columnconfigure(0, weight=1, uniform="p")
        bottom.columnconfigure(1, weight=1, uniform="p")
        heading = tk.Label(root, bg=BG, fg=GOLD, font=("Helvetica", 22, "bold"))
        heading.pack(pady=(14, 0))
        question = tk.Label(root, bg=BG, fg=TXT, font=("Helvetica", 30, "bold"), wraplength=1100, justify="center")
        question.pack(pady=10, padx=40)
        opt_labels = []
        for _ in range(5):
            lab = tk.Label(root, anchor="w", font=("Helvetica", 24), padx=20, pady=6, bg=BG, fg=TXT)
            lab.pack(fill="x", padx=120, pady=3)
            opt_labels.append(lab)
        packed = set(range(5))
        message = tk.Label(root, bg=BG, fg=GOLD, font=("Helvetica", 24, "bold"))
        message.pack(pady=(10, 0))
        timer = tk.Label(root, bg=BG, fg=TXT, font=("Helvetica", 44, "bold"))
        timer.pack()

        panels = []
        for _ in range(2):
            f = tk.Frame(bottom, bg=PANEL, highlightthickness=6, highlightbackground=PANEL)
            nm = tk.Label(f, font=("Helvetica", 34, "bold"), fg=TXT, bg=PANEL)
            nm.pack(pady=(8, 0))
            sc = tk.Label(f, font=("Helvetica", 84, "bold"), fg=TXT, bg=PANEL)
            sc.pack()
            st = tk.Label(f, font=("Helvetica", 18), fg=DIM, bg=PANEL)
            st.pack(pady=(0, 8))
            panels.append((f, nm, sc, st))

        def on_size(e):
            if e.widget is root:
                question.configure(wraplength=max(400, root.winfo_width() - 120))

        root.bind("<Configure>", on_size)
        shown = {"n": -1}

        def layout(n):
            for f, *_ in panels:
                f.grid_forget()
            if n == 1:
                panels[0][0].grid(row=0, column=0, columnspan=2, padx=260, sticky="nsew")
            elif n >= 2:
                panels[0][0].grid(row=0, column=0, padx=15, sticky="nsew")
                panels[1][0].grid(row=0, column=1, padx=15, sticky="nsew")

        def paint(i, bg, edge):
            f, nm, sc, st = panels[i]
            f.configure(bg=bg, highlightbackground=edge)
            for w in (nm, sc, st):
                w.configure(bg=bg)

        def on_close():
            self.ok = False
            try:
                root.destroy()
            except Exception:
                pass

        root.protocol("WM_DELETE_WINDOW", on_close)

        def tick():
            if self.closing:
                on_close()
                return
            try:
                with self.lock:
                    s = dict(self.state)
                players = s["players"]
                n = len(players)
                if n != shown["n"]:
                    layout(n)
                    shown["n"] = n
                heading.configure(text=s["heading"])
                question.configure(text=s["question"], fg=s.get("qcolor") or TXT,
                                   font=("Helvetica", int(s.get("qsize") or 30), "bold"))
                message.configure(text=s["message"])
                opts, rev = s["options"], s["reveal"]
                for i, lab in enumerate(opt_labels):
                    if i < len(opts):
                        if i not in packed:
                            lab.pack(fill="x", padx=120, pady=3, before=message)
                            packed.add(i)
                        if s["numbered"]:
                            pre = f"{i + 1}    "
                        else:
                            pre = "•    " if s.get("bullets", True) else ""
                        bg = PANEL
                        if rev:
                            if rev.get("correct") == i:
                                bg = GREEN
                            elif rev.get("chosen") == i:
                                bg = FUN if rev.get("fun") else BAD
                        lab.configure(text=pre + opts[i], bg=bg)
                    elif i in packed:
                        lab.pack_forget()
                        packed.discard(i)
                dl = s["deadline"]
                if dl:
                    left = max(0, int(dl - time.monotonic() + 0.99))
                    timer.configure(text=str(left), fg="#ff6b6b" if left <= 5 else TXT)
                else:
                    timer.configure(text="")
                for i in range(2):
                    if i < n:
                        p = players[i]
                        f, nm, sc, st = panels[i]
                        nm.configure(text=p["name"])
                        sc.configure(text=str(p["score"]))
                        st.configure(text=f"{p['right']} right    {p['wrong']} wrong")
                        bg = {"good": GREEN, "bad": BAD, "fun": FUN}.get(p.get("flash"), PANEL)
                        paint(i, bg, GOLD if s["active"] == i else bg)
            except Exception as e:  # never let one bad frame stop the display
                log.debug("scoreboard frame error: %s", e)
            root.after(100, tick)

        self.ok = True
        self.ready.set()
        tick()
        root.mainloop()
        self.ok = False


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

    The arm's own buzzer (used as the 'go' beep of the reaction game) is only available
    with the rclpy backend; otherwise the beep comes from the speaker.
    """

    def __init__(self, dry_run, backend="cli"):
        self.dry_run = dry_run
        self.backend = backend
        self.node = None
        self._rclpy = None
        self.buzzer_pub = None
        self._BuzzerState = None
        if backend == "cli":
            if not dry_run and not shutil.which("ros2"):
                raise RuntimeError("'ros2' command not found - source your ROS2 setup.zsh first")
            return
        import rclpy
        from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
        from std_srvs.srv import Trigger
        try:
            from ros_robot_controller_msgs.msg import BuzzerState
        except ImportError:
            BuzzerState = None

        self._rclpy = rclpy
        self._ServoPosition = ServoPosition
        self._ServosPosition = ServosPosition
        rclpy.init()
        self.node = rclpy.create_node("jetarm_buddy")
        self.pub = self.node.create_publisher(ServosPosition, SERVO_TOPIC, 1)
        if BuzzerState is not None:
            self._BuzzerState = BuzzerState
            self.buzzer_pub = self.node.create_publisher(BuzzerState, BUZZER_TOPIC, 1)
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

    def beep(self, freq=BUZZER_FREQ, on_time=0.15, off_time=0.1, repeat=1):
        """Sound the arm's own buzzer (safe in dry run too: nothing moves).
        Returns the time it was sent (time.monotonic()), or None when no controller
        is listening - the caller then uses the speaker instead."""
        pub = self.buzzer_pub
        if pub is None or pub.get_subscription_count() == 0:
            return None
        msg = self._BuzzerState()
        msg.freq = int(freq)
        msg.on_time = float(on_time)
        msg.off_time = float(off_time)
        msg.repeat = int(repeat)
        t0 = time.monotonic()
        pub.publish(msg)
        return t0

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
        if self.buzzer_pub is not None:
            try:
                node.destroy_publisher(self.buzzer_pub)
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

    def __init__(self, arm, voice, jokes, fx, board=None):
        self.arm, self.voice, self.jokes, self.fx = arm, voice, jokes, fx
        self.board = board or ScoreBoard()
        self.board.key_cb = self.handle_key    # keys pressed while the scoreboard window is in front
        self.stop = None                       # set to the main stop Event by main()
        self.quiz_abort = threading.Event()    # key 0 stops a running quiz / reaction game
        self.quiz_used = {}                    # questions already asked, per bank
        self.best_quiz = 0
        self.mode = "simon"                    # which game reads the answers: simon / quiz
        self.accept = set()                    # answers the running game accepts
        self.space_q = queue.Queue()           # SPACE presses (timestamps) for the reaction game
        self.reaction_on = threading.Event()   # set while the reaction game runs
        self.typing = False                    # True while a player types a name
        self.typed = ""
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
            elif intent == "quiz":
                self._quiz()
            elif intent == "reaction":
                self._reaction()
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

    # ---- keyboard (terminal and scoreboard window both end up here) ----
    def handle_key(self, raw, t_key=None):
        """One key press. t_key = when it was pressed (time.monotonic()), for the reaction game."""
        t_key = t_key if t_key is not None else time.monotonic()
        if self.typing:                      # a player is typing a name
            self.type_key(raw)
            return
        if raw == " ":                       # the reaction game's button
            if self.reaction_on.is_set():
                self.space_q.put(t_key)
            return
        ch = raw.lower()
        if ch == "q":
            if self.stop is not None:
                self.stop.set()
        elif self.answering.is_set() and self.key_answer(ch):
            pass
        elif ch == "0":
            self.quiz_abort.set()
        elif ch in KEYMAP:
            threading.Thread(target=self.do, args=(KEYMAP[ch],), daemon=True).start()
        elif ch == "?":
            print(HELP)

    def type_key(self, raw):
        """Collect a typed name: letters, Backspace, Enter to finish (0 on an empty line stops the game)."""
        if raw in ("\r", "\n"):
            text = " ".join(self.typed.split())
            if text:
                self.answer_q.put("@" + text)
                self.typed = ""
            return
        if raw in ("\x7f", "\x08"):
            self.typed = self.typed[:-1]
        elif raw == "\x1b":
            self.typed = ""
        elif raw == "0" and not self.typed:
            self.quiz_abort.set()
            return
        elif (raw.isalpha() or raw in " -'") and len(self.typed) < 14:
            self.typed += raw
        self.board.set(message=f"Type your name:  {self.typed}_    (Enter = done)")
        print(f"\r  name> {self.typed}          ", end="", flush=True)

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
            w = NUMBER_WORDS.get(w, w)
            if w in self.accept:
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
        self.mode = "simon"
        self.accept = set(SIMON_MOVES)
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

    # ---- shared by the quiz and the reaction game: players, names, answers ----
    def _quit_requested(self):
        return self.quiz_abort.is_set() or (self.stop is not None and self.stop.is_set())

    def _wait_one(self, accept, seconds, typed=False):
        """Wait for ONE answer from `accept` (spoken, or typed on the keyboard).
        typed=True also lets the player TYPE a free text (name) + Enter; that comes back as '@text'.
        Returns the answer, or None when the time runs out."""
        while not self.answer_q.empty():
            try:
                self.answer_q.get_nowait()
            except queue.Empty:
                break
        self.accept = set(accept)
        self.mode = "quiz"
        if typed:
            self.typed = ""
            self.typing = True
        self.mute_until = time.monotonic() + 0.8  # skip the echo of our own voice
        self.reset_needed.set()
        self.answering.set()
        deadline = time.monotonic() + seconds
        try:
            while time.monotonic() < deadline and not self._quit_requested():
                try:
                    w = self.answer_q.get(timeout=0.2)
                except queue.Empty:
                    if typed and self.typed:  # somebody is typing: give them time
                        deadline = max(deadline, time.monotonic() + 5)
                    continue
                if w in self.accept or (typed and w.startswith("@")):
                    return w
        finally:
            self.answering.clear()
            self.typing = False
            if typed:
                if self.typed:
                    print()
                self.typed = ""
        return None

    def _draw(self, key, bank, n, now_used):
        """n questions from a bank, not used in earlier quizzes (until the bank runs out)."""
        used = self.quiz_used.setdefault(key, set())
        fresh = [q for q in bank if q[0] not in used and q[0] not in now_used]
        if len(fresh) < n:
            used.clear()
            fresh = [q for q in bank if q[0] not in now_used]
        random.shuffle(fresh)
        chosen = fresh[:n]
        for q in chosen:
            used.add(q[0])
            now_used.add(q[0])
        return chosen

    def _typed_name(self, text, taken_l):
        name = clean_typed_name(text)
        if not name:
            return None
        if name.lower() in taken_l:
            name += " 2"
        return name

    def _player_name(self, idx, taken):
        """Ask for a name (spoken or typed); if it is not understood, the player picks a short name."""
        who = ORDINALS[idx]
        taken_l = {t.lower() for t in taken}
        names = set(QUIZ_NAMES) - taken_l
        self.board.set(message="Say your name  -  or type it and press Enter")
        for attempt in range(2):
            if attempt == 0:
                self.voice.say(self.pick("quiz_ask_name").format(who=who))
            else:
                self.voice.say("I did not catch that. Please say just your first name again, "
                               "or type it and press Enter.")
            w = self._wait_one(names, QUIZ_NAME_SECONDS, typed=True)
            if w:
                name = self._typed_name(w[1:], taken_l) if w.startswith("@") else w.capitalize()
                if name:
                    self.voice.say(self.pick("quiz_nice").format(name=name))
                    return name
            if self._quit_requested():
                return who
        nicks = [n for n in QUIZ_NICKNAMES if n.lower() not in taken_l]
        menu = " ".join(f"Say {NUM_TEXT[i]} for {n}." for i, n in enumerate(nicks))
        self.board.set(message="Pick a short name: say or press its number  " +
                       "  ".join(f"{i + 1}={n}" for i, n in enumerate(nicks)))
        self.voice.say("I could not catch your name, so let us pick a short name. " + menu)
        w = self._wait_one({str(i + 1) for i in range(len(nicks))}, QUIZ_NAME_SECONDS + 4)
        name = nicks[int(w) - 1] if w else random.choice(nicks)
        self.voice.say(f"Great! I will call you {name}.")
        return name

    # ---- Bosch Tech Quiz ----
    def _quiz_plan(self, n_players):
        """One question list per player: Bosch + tech mixed, fun questions in between."""
        now_used, plans = set(), []
        for _ in range(n_players):
            reals = (self._draw("bosch", BOSCH_QUESTIONS, QUIZ_BOSCH_PER_PLAYER, now_used)
                     + self._draw("tech", TECH_QUESTIONS, QUIZ_TECH_PER_PLAYER, now_used))
            random.shuffle(reals)
            funs = self._draw("fun", FUN_QUESTIONS, QUIZ_FUN_PER_PLAYER, now_used)
            seq = [("real", q) for q in reals]
            for k in range(len(funs) - 1, -1, -1):
                pos = max(1, len(seq) * (k + 1) // (len(funs) + 1))
                seq.insert(pos, ("fun", funs[k]))
            plans.append(seq)
        return plans

    def _quiz_player_count(self):
        for attempt in range(2):
            self.voice.say(self.pick("quiz_how_many") if attempt == 0
                           else "Sorry, I did not hear that. Please say one or two.")
            w = self._wait_one({"1", "2"}, QUIZ_NAME_SECONDS + 2)
            if w:
                return int(w)
            if self._quit_requested():
                break
        self.voice.say("No answer, so we will play with one player.")
        return 1

    def _quiz(self):
        """Bosch Tech Quiz: JetArm hosts 1-2 players, turn by turn, with a live scoreboard."""
        self.quiz_abort.clear()
        total = QUIZ_BOSCH_PER_PLAYER + QUIZ_TECH_PER_PLAYER + QUIZ_FUN_PER_PLAYER
        self.board.set(mode="intro", heading="Welcome!", question="Bosch Tech Quiz",
                       options=["Questions about Bosch, robots, A I and future technology",
                                "Up to 2 players, answer with 1  2  3  4 (or say it)"],
                       numbered=False, players=[], active=None, reveal=None, deadline=None,
                       message="Get ready to play!")
        self.fx.play("jingle")
        self.voice.say(self.pick("quiz_intro"))
        n = self._quiz_player_count()
        players = []
        for i in range(n):
            if self._quit_requested():
                break
            name = self._player_name(i, [p["name"] for p in players])
            players.append({"name": name, "score": 0, "right": 0, "wrong": 0, "flash": None})
            self.board.set(players=[dict(p) for p in players], message=f"Welcome, {name}!")
        if self._quit_requested() or not players:
            self._quiz_stopped()
            return
        plans = self._quiz_plan(len(players))
        self.voice.say(self.pick("quiz_rules").format(
            total=total, pts=QUIZ_POINTS_RIGHT, pen=QUIZ_POINTS_WRONG))
        for qi in range(total):
            for pi in range(len(players)):
                if self._quit_requested():
                    break
                self._quiz_ask(pi, players, plans[pi][qi], qi + 1, total)
            if self._quit_requested():
                break
        if self._quit_requested():
            self._quiz_stopped()
            return
        self._quiz_finish(players)

    def _quiz_stopped(self):
        aborted = self.quiz_abort.is_set()
        self.board.set(mode="idle", heading="Ready to play?", question='Say  "start the quiz"  to begin',
                       options=["Up to 2 players at a time",
                                'Or say  "reaction game"  for the speed challenge (up to 5 players)'],
                       numbered=False, players=[], active=None,
                       reveal=None, deadline=None, message="Bosch Tech Quiz  |  hosted by JetArm")
        if aborted and not (self.stop is not None and self.stop.is_set()):
            self.voice.say(self.pick("quiz_abort"))

    def _quiz_ask(self, pi, players, item, qno, total):
        kind, q = item
        p = players[pi]
        name = p["name"]
        for pl in players:
            pl["flash"] = None
        if kind == "fun":
            text, pairs = q
            options = [o for o, _ in pairs]
            correct = None
        else:
            text, right, wrongs = q
            options = [right] + list(wrongs)
            random.shuffle(options)
            correct = options.index(right)
        head = f"{name}   -   question {qno} of {total}" + ("   (FUN ROUND, 0 points)" if kind == "fun" else "")
        msg = ("Fun round: no points either way!" if kind == "fun"
               else f"Right answer +{QUIZ_POINTS_RIGHT}      Wrong answer -{QUIZ_POINTS_WRONG}")
        self.board.set(mode="question", players=[dict(x) for x in players], active=pi, heading=head,
                       question=text, options=options, numbered=True, reveal=None, deadline=None, message=msg)
        self.voice.say(self.pick("quiz_turn").format(name=name))
        if kind == "fun":
            self.voice.say(self.pick("quiz_fun_intro"))
        self.voice.say(text)
        self.voice.say(" ".join(f"Option {NUM_TEXT[i]}. {o}." for i, o in enumerate(options)))
        if self._quit_requested():
            return
        self.board.set(deadline=time.monotonic() + QUIZ_ANSWER_SECONDS)
        w = self._wait_one({str(i + 1) for i in range(len(options))}, QUIZ_ANSWER_SECONDS)
        self.board.set(deadline=None)
        if self._quit_requested():
            return
        chosen = int(w) - 1 if w else None
        log.info("Quiz: %s answered %s (right=%s)", name, w, None if correct is None else correct + 1)

        if kind == "fun":
            p["flash"] = "fun"
            self.board.set(players=[dict(x) for x in players],
                           reveal={"correct": None, "chosen": chosen, "fun": True},
                           message="Fun round - no points!")
            line = self.pick("quiz_fun_timeout") if chosen is None else q[1][chosen][1]
            self.fx.play("rimshot" if random.random() < 0.5 else "laugh")
            self._speak_and_do(line, "sway" if chosen is not None else None)
            time.sleep(0.5)
            return

        answer = options[correct]
        reveal = {"correct": correct, "chosen": chosen, "fun": False}
        if chosen is None:
            self.board.set(reveal=reveal, message="Time is up!")
            self._speak_and_do(self.pick("quiz_timeout").format(name=name, answer=answer), "shake")
        elif chosen == correct:
            p["score"] += QUIZ_POINTS_RIGHT
            p["right"] += 1
            p["flash"] = "good"
            self.board.set(players=[dict(x) for x in players], reveal=reveal,
                           message=f"Correct!  +{QUIZ_POINTS_RIGHT}")
            self.fx.play("correct")
            self._speak_and_do(self.pick("quiz_right").format(
                name=name, pts=QUIZ_POINTS_RIGHT, answer=answer), "nod")
        else:
            old = p["score"]
            new = old - QUIZ_POINTS_WRONG
            if QUIZ_MIN_SCORE is not None:
                new = max(QUIZ_MIN_SCORE, new)
            lost = old - new
            p["score"] = new
            p["wrong"] += 1
            p["flash"] = "bad"
            self.board.set(players=[dict(x) for x in players], reveal=reveal,
                           message=f"Wrong!  -{lost}" if lost else "Wrong!")
            self.fx.play("wrong")
            pool = "quiz_wrong" if lost else "quiz_wrong_zero"
            self._speak_and_do(self.pick(pool).format(name=name, pts=lost, answer=answer), "shake")
        time.sleep(0.5)

    def _quiz_finish(self, players):
        ranking = sorted(range(len(players)), key=lambda i: players[i]["score"], reverse=True)
        winner = None
        tie = len(players) == 2 and players[0]["score"] == players[1]["score"]
        if len(players) == 2 and not tie:
            winner = ranking[0]
        lines = [f"{p['name']}:  {p['score']} points   ({p['right']} right, {p['wrong']} wrong)" for p in players]
        if winner is not None:
            title = f"WINNER: {players[winner]['name']}!"
        elif tie:
            title = "IT IS A TIE!"
        else:
            title = f"Well played, {players[0]['name']}!"
        for p in players:
            p["flash"] = None
        self.board.set(mode="final", heading="FINAL SCORES", question=title, options=lines, numbered=False,
                       players=[dict(p) for p in players], active=winner, reveal=None, deadline=None,
                       message='Say  "start the quiz"  to play again')
        self.voice.say(self.pick("quiz_end_intro"))
        best_possible = (QUIZ_BOSCH_PER_PLAYER + QUIZ_TECH_PER_PLAYER) * QUIZ_POINTS_RIGHT
        for p in players:
            ratio = p["score"] / best_possible if best_possible else 0
            tier = "quiz_great" if ratio >= 0.8 else "quiz_ok" if ratio >= 0.4 else "quiz_low"
            self.voice.say(self.pick("quiz_result").format(name=p["name"], score=p["score"], right=p["right"]))
            self.voice.say(self.pick(tier))
        self.fx.play("applause")
        if winner is not None:
            self._speak_and_do(self.pick("quiz_winner").format(
                name=players[winner]["name"], score=players[winner]["score"]), "wave")
        elif tie:
            self._speak_and_do(self.pick("quiz_tie").format(score=players[0]["score"]), "wave")
        top = max(players, key=lambda p: p["score"])
        if top["score"] > self.best_quiz:
            if self.best_quiz > 0:
                self.voice.say(self.pick("quiz_record"))
            self.best_quiz = top["score"]
        self._quiz_save(players)
        self._speak_and_do(self.pick("quiz_bye"), "wave")

    def _quiz_save(self, players):
        try:
            QUIZ_SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
            new = not QUIZ_SCORES_FILE.exists()
            now = get_now()
            with QUIZ_SCORES_FILE.open("a", encoding="utf-8") as f:
                if new:
                    f.write("date,time,name,score,right,wrong,players\n")
                for p in players:
                    f.write(f"{now:%Y-%m-%d},{now:%H:%M},{p['name']},{p['score']},{p['right']},"
                            f"{p['wrong']},{len(players)}\n")
            log.info("Quiz scores saved to %s", QUIZ_SCORES_FILE)
        except Exception as e:
            log.warning("Could not save quiz scores (%s)", e)

    # ---- Reaction Challenge ----
    def _reaction_player_count(self):
        accept = {str(i) for i in range(1, REACTION_MAX_PLAYERS + 1)}
        self.board.set(message="How many players?  Say one to five, or press 1 - 5")
        for attempt in range(2):
            self.voice.say(self.pick("reaction_how_many") if attempt == 0
                           else "Sorry, I did not hear that. Please say a number from one to five.")
            w = self._wait_one(accept, QUIZ_NAME_SECONDS + 3)
            if w:
                return int(w)
            if self._quit_requested():
                break
        self.voice.say("No answer, so we will play with one player.")
        return 1

    def _reaction_board(self, players, current=None, heading="", big="", color=None, size=54, message=""):
        """Show the ranking (fastest first) and a big status text (GET READY / WAIT / GO / 312 ms)."""
        order = reaction_rank(players)
        rows = reaction_rows(players)
        leader = 0 if order and order[0]["best"] is not None else None
        cur = None
        if current is not None:
            cur = next((i for i, q in enumerate(order) if q is players[current]), None)
        self.board.set(mode="question", heading=heading, question=big, qcolor=color, qsize=size,
                       bullets=False, numbered=False, options=rows, players=[], active=None,
                       reveal={"correct": leader, "chosen": cur, "fun": True},
                       deadline=None, message=message)
        if not self.board.ok:
            log.info("RANKING  %s", "  |  ".join(rows))

    def _drain_space(self):
        while not self.space_q.empty():
            try:
                self.space_q.get_nowait()
            except queue.Empty:
                break

    def _reaction(self):
        """Reaction Challenge: up to 5 players, the fastest SPACE press after the beep wins."""
        self.quiz_abort.clear()
        self.reaction_on.set()
        try:
            self._reaction_game()
        finally:
            self.reaction_on.clear()

    def _reaction_game(self):
        record_before = reaction_record()
        self.board.set(mode="intro", heading="Reaction Challenge", question="Press SPACE at the beep!",
                       options=[f"Up to {REACTION_MAX_PLAYERS} players, {REACTION_ATTEMPTS} tries each",
                                "The fastest reaction time wins",
                                "Press too early and that try is lost"],
                       numbered=False, players=[], active=None, reveal=None, deadline=None,
                       message="Get ready to play!")
        self.fx.play("jingle")
        self.voice.say(self.pick("reaction_intro"))
        n = self._reaction_player_count()
        players = []
        for i in range(n):
            if self._quit_requested():
                break
            name = self._player_name(i, [p["name"] for p in players])
            players.append({"name": name, "results": [], "best": None})
            self._reaction_board(players, heading="Reaction Challenge", big="Players", size=44,
                                 color=COL_GOLD, message=f"Welcome, {name}!")
        if self._quit_requested() or not players:
            self._quiz_stopped()
            return
        self.voice.say(self.pick("reaction_rules").format(tries=REACTION_ATTEMPTS))
        for pi in range(len(players)):
            for attempt in range(1, REACTION_ATTEMPTS + 1):
                if self._quit_requested():
                    break
                self._reaction_round(pi, players, attempt)
            if self._quit_requested():
                break
        if self._quit_requested():
            self._quiz_stopped()
            return
        self._reaction_finish(players, record_before)

    def _reaction_round(self, pi, players, attempt):
        p = players[pi]
        name = p["name"]
        heading = f"{name}   -   try {attempt} of {REACTION_ATTEMPTS}"
        self._reaction_board(players, current=pi, heading=heading, big="GET READY", color=COL_GOLD,
                             size=64, message="Hands on the SPACE BAR!")
        pool = "reaction_ready_first" if attempt == 1 else "reaction_ready"
        self.voice.say(self.pick(pool).format(name=name, n=attempt, total=REACTION_ATTEMPTS))
        if self._quit_requested():
            return
        # From here on the arm stays perfectly still and silent: no hint when the beep comes.
        self._drain_space()
        self._reaction_board(players, current=pi, heading=heading, big="WAIT FOR THE BEEP...",
                             color=COL_STOP, size=54, message="Do not press yet!")
        early = False
        if REACTION_COUNTDOWN:
            for word in ("Three.", "Two.", "One."):
                self.voice.say(word)
                if not self.space_q.empty():
                    early = True
                    break
        if not early:
            lo, hi = REACTION_PAUSE if REACTION_COUNTDOWN else (2.0, 5.0)
            end = time.monotonic() + random.uniform(lo, hi)
            while time.monotonic() < end and not self._quit_requested():
                if not self.space_q.empty():
                    early = True
                    break
                time.sleep(0.005)
        if self._quit_requested():
            return

        outcome, ms = "early", None
        if not early:
            t0 = self.arm.beep() if self.arm else None       # the arm's own buzzer
            if t0 is None:                                    # no buzzer: beep from the speaker
                self.fx.play("beep", wait=False)
                t0 = time.monotonic()
            self.board.set(question="GO!   PRESS SPACE", qcolor=COL_GO, qsize=72,
                           message="Press the SPACE BAR now!")
            outcome = "slow"
            deadline = t0 + REACTION_TIMEOUT
            while time.monotonic() < deadline and not self._quit_requested():
                try:
                    tp = self.space_q.get(timeout=0.02)
                except queue.Empty:
                    continue
                rt = (tp - t0) * 1000.0
                if rt < REACTION_MIN_MS:
                    outcome = "early"          # pressed before the beep, or impossibly fast
                else:
                    outcome, ms = "ok", int(round(rt))
                break
        if self._quit_requested():
            return

        if outcome == "ok":
            p["results"].append(ms)
            p["best"] = best_ms(p["results"])
            self._reaction_board(players, current=pi, heading=heading, big=f"{ms} ms", color=COL_GO,
                                 size=80, message="Nice!" if ms < 400 else "Try to be faster!")
            if ms < 280:
                self.fx.play("correct")
            line = self.pick(reaction_tier(ms)).format(name=name, ms=ms)
            self._speak_and_do(line, "nod" if ms < 400 else None)
        elif outcome == "early":
            p["results"].append("early")
            self._reaction_board(players, current=pi, heading=heading, big="TOO EARLY!", color=COL_STOP,
                                 size=72, message="False start - this try is lost")
            self.fx.play("wrong")
            self._speak_and_do(self.pick("reaction_early").format(name=name), "shake")
        else:
            p["results"].append("slow")
            self._reaction_board(players, current=pi, heading=heading, big="TOO SLOW!", color=COL_STOP,
                                 size=72, message="No press detected")
            self._speak_and_do(self.pick("reaction_slow").format(name=name), "shake")
        log.info("Reaction: %s try %d -> %s", name, attempt, ms if outcome == "ok" else outcome)
        time.sleep(0.8)

    def _reaction_finish(self, players, record_before):
        order = reaction_rank(players)
        valid = [p for p in order if p["best"] is not None]
        winner = valid[0] if valid else None
        tie = len(valid) >= 2 and valid[0]["best"] == valid[1]["best"]
        if winner is None:
            title = "No valid times"
        elif tie:
            title = "PHOTO FINISH!"
        elif len(players) == 1:
            title = f"Well done, {winner['name']}!"
        else:
            title = f"WINNER: {winner['name']}  -  {winner['best']} ms"
        self.board.set(mode="final", heading="FINAL RESULTS", question=title, qcolor=COL_GOLD, qsize=44,
                       options=reaction_rows(players), numbered=False, bullets=False, players=[],
                       active=None, reveal={"correct": 0 if winner else None, "chosen": None, "fun": False},
                       deadline=None, message='Say  "reaction game"  to play again')
        if not self.board.ok:
            log.info("FINAL  %s", "  |  ".join(reaction_rows(players)))
        if winner is None:
            self._speak_and_do(self.pick("reaction_none"), "shake")
        else:
            self.fx.play("applause")
            if len(players) == 1:
                self._speak_and_do(self.pick("reaction_solo").format(name=winner["name"], ms=winner["best"]), "wave")
            elif tie:
                self._speak_and_do(self.pick("reaction_tie").format(
                    a=valid[0]["name"], b=valid[1]["name"], ms=winner["best"]), "wave")
            else:
                self._speak_and_do(self.pick("reaction_winner").format(
                    name=winner["name"], ms=winner["best"]), "wave")
            for k in range(1, min(3, len(valid))):
                if tie and k == 1:
                    continue
                self.voice.say(f"Number {k + 1}: {valid[k]['name']}, {valid[k]['best']} milliseconds.")
            if record_before and winner["best"] < record_before[1]:
                self.voice.say(self.pick("reaction_record").format(name=winner["name"], ms=winner["best"]))
        self._reaction_save(players, order)
        self._speak_and_do(self.pick("reaction_bye"), "wave")

    def _reaction_save(self, players, order):
        try:
            REACTION_SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
            new = not REACTION_SCORES_FILE.exists()
            now = get_now()
            with REACTION_SCORES_FILE.open("a", encoding="utf-8") as f:
                if new:
                    f.write("date,time,name,best_ms,avg_ms,tries,false_starts,rank,players\n")
                for rank, p in enumerate(order, 1):
                    vals = [r for r in p["results"] if isinstance(r, int)]
                    avg = int(round(sum(vals) / len(vals))) if vals else ""
                    best = p["best"] if p["best"] is not None else ""
                    early = sum(1 for r in p["results"] if r == "early")
                    f.write(f"{now:%Y-%m-%d},{now:%H:%M},{p['name']},{best},{avg},{len(p['results'])},"
                            f"{early},{rank},{len(players)}\n")
            log.info("Reaction results saved to %s", REACTION_SCORES_FILE)
        except Exception as e:
            log.warning("Could not save reaction results (%s)", e)

    def key_answer(self, ch):
        """Turn a typed key into an answer for the running game. True = used."""
        if self.mode == "simon":
            w = GAME_KEYS.get(ch)
        else:
            w = ch if (len(ch) == 1 and ch in "123456") else None
        if w and w in self.accept:
            self.answer_q.put(w)
            return True
        return False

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


def usable_grammar():
    """GRAMMAR minus quiz names that the Vosk model does not know."""
    words_file = Path(MODEL_PATH) / "graph" / "words.txt"
    try:
        vocab = {ln.split()[0] for ln in words_file.read_text(errors="ignore").splitlines() if ln.strip()}
    except Exception:
        return GRAMMAR
    dropped = sorted(n for n in set(QUIZ_NAMES) if n not in vocab)
    if dropped:
        log.info("Names the voice model does not know (skipped; those players type their name or get short names): %s",
                 dropped)
    return [p for p in GRAMMAR if p not in dropped]


def listen_loop(on_intent, blocked, reset_needed, stop, on_text=None):
    """Offline Vosk, restricted to the small grammar above so short words are reliable."""
    import sounddevice as sd
    import numpy as np
    from vosk import KaldiRecognizer, Model, SetLogLevel

    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    rec = KaldiRecognizer(model, SAMPLE_RATE, json.dumps(usable_grammar()))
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
    "k": "simon", "x": "crowd", "u": "quiz", "v": "reaction",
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
    "  k Simon Says | x crowd energy meter | u Bosch Tech Quiz | v REACTION CHALLENGE\n"
    "  0 = stop the quiz / reaction game\n"
    "  (in the quiz: keys 1 2 3 4 = answers | in the reaction game: SPACE BAR at the beep)\n"
    "  (asked for a name? say it, or type it and press Enter)\n"
    "  (in Simon Says: w up | a left | s down | d right, or 1 2 3 4 = left right up down)\n"
    "  ? help | q quit"
)


def key_loop(buddy, stop):
    """Read single key presses from the terminal (no Enter needed) and pass them to the buddy."""
    if not sys.stdin.isatty():
        stop.wait()
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # single keypresses, Ctrl-C still works
        print(HELP)
        while not stop.is_set():
            ready, _, _ = select.select([fd], [], [], 0.2)
            if not ready:
                continue
            t_key = time.monotonic()   # time of the press, important for the reaction game
            data = os.read(fd, 64).decode("utf-8", "ignore")
            if len(data) > 1 and data[0] == "\x1b":
                continue               # arrow / function keys send escape sequences: ignore them
            for ch in data:
                buddy.handle_key(ch, t_key)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ----------------------------------- tests -----------------------------------

ALL_INTENTS = [
    "hello", "morning", "afternoon", "evening", "night", "greet", "how_are_you", "name",
    "what_can_you_do", "who_made_you", "how_old", "robot", "time", "sing",
    "compliment", "joke", "crowd", "simon", "quiz", "reaction", "laugh", "applause", "thanks", "bye",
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
        "start the quiz": "quiz", "quiz time": "quiz", "play quiz": "quiz", "one": None, "rahul": None,
        "reaction game": "reaction", "reaction challenge": "reaction", "reaction time": "reaction",
        "play reaction": "reaction",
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
    special = {"joke", "greet", "laugh", "applause", "crowd", "simon", "quiz", "reaction"}
    for i in ALL_INTENTS:
        check(i, i in special or i in POOLS)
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
                 score=50, rounds=5, seq="left, up",
                 name="Rahul", who="Player one", pts=10, pen=5, total=7, answer="1886", right=3,
                 n=1, tries=3, ms=250, a="Rahul", b="Priya", best=250)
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

    print("Quiz question banks")
    for label, bank, per in (("bosch", BOSCH_QUESTIONS, QUIZ_BOSCH_PER_PLAYER),
                             ("tech", TECH_QUESTIONS, QUIZ_TECH_PER_PLAYER)):
        ok = all(len(q) == 3 and len(q[2]) == 3 and len({q[1], *q[2]}) == 4 for q in bank)
        check(f"{label}: {len(bank)} questions, 1 right + 3 different wrong", ok)
        check(f"{label}: enough for two players", len(bank) >= 2 * per)
    check(f"fun: {len(FUN_QUESTIONS)} questions, 4 options + reactions each",
          all(len(q[1]) == 4 for q in FUN_QUESTIONS))
    check("fun: enough for two players", len(FUN_QUESTIONS) >= 2 * QUIZ_FUN_PER_PLAYER)
    check("no duplicate questions", len({q[0] for q in BOSCH_QUESTIONS + TECH_QUESTIONS + FUN_QUESTIONS})
          == len(BOSCH_QUESTIONS + TECH_QUESTIONS + FUN_QUESTIONS))

    print("Reaction challenge")
    sample = [{"name": "A", "best": 300}, {"name": "B", "best": None}, {"name": "C", "best": 250}]
    check("ranking: fastest first, no-time last", [p["name"] for p in reaction_rank(sample)] == ["C", "A", "B"])
    check("best time ignores false starts and misses", best_ms(["early", 310, "slow", 280]) == 280
          and best_ms(["early", "slow"]) is None)
    check("typed names are cleaned", clean_typed_name("  rahul   kumar ") == "Rahul Kumar"
          and clean_typed_name("a1b2c3") == "Abc" and clean_typed_name("123") == ""
          and len(clean_typed_name("abcdefghijklmnopqrstuvwxyz")) <= 14)
    check("speed tiers pick the right pool", reaction_tier(180) == "reaction_fast"
          and reaction_tier(250) == "reaction_good" and reaction_tier(350) == "reaction_ok"
          and reaction_tier(500) == "reaction_meh")
    check("scoreboard rows", reaction_rows(sample)[0].startswith("1.   C   -   250 ms"))
    check(f"short names for {REACTION_MAX_PLAYERS} players", len(QUIZ_NICKNAMES) >= REACTION_MAX_PLAYERS + 1)
    check("number words cover 1-5 players", all(w in NUMBER_WORDS for w in NUM_TEXT[:REACTION_MAX_PLAYERS]))
    check("beep sound builds", len(make_beep()) > 0)
    k = Buddy(None, None, None, None, ScoreBoard())
    k.reaction_on.set()
    k.handle_key(" ", 12.5)
    check("space bar is timestamped while the game runs", k.space_q.get_nowait() == 12.5)
    k.typing = True
    for ch in "ravi\r":
        k.handle_key(ch)
    check("typed name arrives as @text", k.answer_q.get_nowait() == "@ravi")

    print("Vosk vocabulary (are all grammar words known to the model?)")
    words_file = Path(MODEL_PATH) / "graph" / "words.txt"
    if not words_file.exists():
        print(f"  [SKIP] {words_file} not found - check MODEL_PATH")
    else:
        vocab = {ln.split()[0] for ln in words_file.read_text(errors="ignore").splitlines() if ln.strip()}
        names_missing = sorted(n for n in QUIZ_NAMES if n not in vocab)
        missing = sorted({w for p in GRAMMAR if p != "[unk]" and p not in QUIZ_NAMES
                          for w in p.split() if w not in vocab})
        check("all words in vocabulary", not missing, f"missing: {missing}" if missing else "")
        print(f"  [INFO] quiz names the model knows: {len(QUIZ_NAMES) - len(names_missing)} of {len(QUIZ_NAMES)}"
              + (f" (will be skipped: {names_missing})" if names_missing else ""))

    print()
    print("ALL GOOD" if not fails else f"{fails} CHECK(S) FAILED")


def run_test(name, dry_run, backend, tts):
    if name == "match":
        run_self_check()
        return

    if name == "board":
        board = ScoreBoard()
        board.start()
        pl = [{"name": "Rahul", "score": 0, "right": 0, "wrong": 0, "flash": None},
              {"name": "Priya", "score": 0, "right": 0, "wrong": 0, "flash": None}]
        cp = lambda: [dict(p) for p in pl]
        board.set(mode="question", players=cp(), active=0, heading="Rahul   -   question 1 of 7",
                  question="In which year was Bosch founded by Robert Bosch?",
                  options=["1902", "1886", "1926", "1950"], numbered=True, reveal=None,
                  message="Right answer +10      Wrong answer -5", deadline=time.monotonic() + 6)
        time.sleep(4)
        pl[0].update(score=10, right=1, flash="good")
        board.set(players=cp(), reveal={"correct": 1, "chosen": 1, "fun": False}, message="Correct!  +10",
                  deadline=None)
        time.sleep(3)
        pl[1].update(wrong=1, flash="bad")
        board.set(players=cp(), active=1, heading="Priya   -   question 1 of 7",
                  reveal={"correct": 2, "chosen": 0, "fun": False}, message="Wrong!")
        time.sleep(3)
        pl[0]["flash"] = pl[1]["flash"] = None
        board.set(mode="final", heading="FINAL SCORES", question="WINNER: Rahul!", numbered=False,
                  options=["Rahul:  10 points", "Priya:  0 points"], players=cp(), active=0, reveal=None,
                  message='Say  "start the quiz"  to play again')
        time.sleep(4)
        # reaction-game look: ranking list, big status text, no player panels
        rp = [{"name": "Rahul", "results": [312, "early", 289], "best": 289},
              {"name": "Priya", "results": [301], "best": 301},
              {"name": "Ravi", "results": [], "best": None}]
        board.set(mode="question", heading="Ravi   -   try 1 of 3", question="GO!   PRESS SPACE", qcolor=COL_GO,
                  qsize=72, bullets=False, numbered=False, options=reaction_rows(rp), players=[], active=None,
                  reveal={"correct": 0, "chosen": 2, "fun": True}, message="Press the SPACE BAR now!")
        time.sleep(5)
        board.close()
        time.sleep(0.6)
        return

    if name == "sfx":
        fx = SoundFX()
        for s in ("laugh", "applause", "rimshot", "jingle", "correct", "wrong", "beep"):
            fx.play(s)
            time.sleep(0.6)
        return

    if name == "beep":
        arm = make_arm(dry_run, backend)
        fx = SoundFX()
        try:
            time.sleep(1.5)  # give ROS a moment to find the buzzer subscriber
            for i in range(3):
                t0 = arm.beep() if arm else None
                log.info("Beep %d via the %s", i + 1, "ARM BUZZER" if t0 is not None else "SPEAKER (arm buzzer not available)")
                if t0 is None:
                    fx.play("beep")
                time.sleep(1.0)
        finally:
            if arm:
                arm.close()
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

    if name in ("crowd", "simon", "quiz", "reaction"):
        arm = make_arm(dry_run, backend)
        board = ScoreBoard()
        if name in ("quiz", "reaction"):
            board.start()
        buddy = Buddy(arm, Voice(tts), None, SoundFX(), board)
        stop = threading.Event()
        buddy.stop = stop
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
            board.close()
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
                if intent in ("quiz", "reaction"):
                    continue  # need players: use --test quiz / --test reaction
                log.info("=============== %s ===============", intent)
                buddy.do(intent)
                time.sleep(1.0)
            if arm:
                arm.go_off()
        finally:
            if arm:
                arm.close()


def main():
    ap = argparse.ArgumentParser(description="JetArm Buddy - step 1 (v7)")
    ap.add_argument("--test", choices=["match", "tts", "sfx", "joke", "time", "mic", "wave", "gesture",
                                       "crowd", "simon", "quiz", "reaction", "beep", "board", "intents"],
                    help="test one module")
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
    board = ScoreBoard()
    board.start()
    buddy = Buddy(arm, voice, JokeBook(JOKES_FILE), SoundFX(), board)
    stop = threading.Event()
    buddy.stop = stop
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
        board.close()
        if arm:
            arm.close()


if __name__ == "__main__":
    main()
