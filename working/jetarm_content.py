"""JetArm Buddy content: what the mic listens for and what the robot says.

Passed to jetarm_buddy_wake.py with --content (default: jetarm_content.py next to it).
"""

# Scripted host/co-host dialogue, heard in this order: (intent, host cue phrases, robot reply, gesture)
SCRIPT = [
    ("script_begin", ["annual day celebrations"], "Excuse me!", "wave"),
    ("script_someone", ["trying to say something"], "Yes. Me!", "nod"),
    ("script_who", ["who are you"], "I'm your co-host!", "wave"),
    ("script_hosted", ["hosted an event before"], "No.", "shake"),
    ("script_neither", ["neither have i"], "Efficiency is my speciality!", "nod"),
    (
        "script_agenda",
        ["first on the agenda"],
        "First up, a beautiful classical dance performance by Sirisha!",
        "wave",
    ),
    ("script_main_host", ["main host here"], "You are!", "nod"),
]
SCRIPT_INTENTS = [(name, phrases) for name, phrases, _, _ in SCRIPT]

INTENTS = [
    ("sleep", ["jet arm sleep", "jet sleep", "go to sleep"]),
    (
        "introduce",
        [
            "introduce yourself",
            "can you introduce yourself",
            "jet arm introduce yourself",
        ],
    ),
    ("wake", ["hey jet arm", "hey jet", "wake up"]),
    ("morning", ["good morning"]),
    ("afternoon", ["good afternoon"]),
    ("evening", ["good evening"]),
    ("night", ["good night"]),
    ("what_can_you_do", ["what can you do"]),
    ("robot", ["are you a robot"]),
    (
        "guests",
        [
            "introduce guests",
            "introduce our guests",
            "jet arm introduce guests",
            "can you introduce the guests",
        ],
    ),
    ("agenda", ["present todays agenda", "present the agenda", "what is the agenda"]),
    ("next_award", ["next award", "present next award"]),
    ("fun_awards", ["presenting fun awards", "present fun awards", "fun awards"]),
    ("face_greet", ["hi jet arm", "hi jetarm"]),
    *SCRIPT_INTENTS,
    ("hello", ["hello", "hi", "hey"]),
]

POOLS = {
    # ---- greetings: Carpe Diem 2026 messages in small chunks, a different chunk each time ----
    # (hi / hello / hey)
    "hello": [
        "Hello, everyone! I am JetArm, a robot arm from Hiwonder, and I am happy to be here for Carpe Diem 2026!",
        "Hi there! Welcome to Carpe Diem 2026. Ready to experiment with me? Let us seize the day together!",
        "Hello and welcome! I am your robotic co-host for Carpe Diem 2026. Let us seize the day!",
        "Hey everyone! Bring your ideas and your energy. I will bring the robotic power!",
        "Hello! Great to see you at Carpe Diem 2026. Say hey JetArm if you want to chat!",
        "Hi! Welcome to Carpe Diem 2026. Ready to have some fun with me?",
    ],
    "morning": [
        "Good morning, everyone! I am JetArm, and I am excited to be part of Carpe Diem 2026!",
        "Good morning! Welcome to Carpe Diem 2026. Ready to experiment with me? Let us seize the day together!",
        "Good morning! I am your robotic co-host, ready to make Carpe Diem 2026 a memorable day.",
        "Good morning! Bring your ideas and your energy. I will bring the robotic power!",
    ],
    "afternoon": [
        "Good afternoon, everyone! I am JetArm, and I am glad to be part of Carpe Diem 2026!",
        "Good afternoon! Welcome to Carpe Diem 2026. Ready to experiment with me? Let us seize the day together!",
        "Good afternoon! I am your robotic co-host, here to make Carpe Diem 2026 a fun day for everyone.",
        "Good afternoon! Bring your ideas and your energy. I will bring the robotic power!",
    ],
    "evening": [
        "Good evening, everyone! I am JetArm, and I am happy to join you at Carpe Diem 2026!",
        "Good evening! Thank you for joining Carpe Diem 2026. Ready to experiment with me? Let us seize the day!",
        "Good evening! I am your robotic co-host, and I hope Carpe Diem 2026 has been a great day for you.",
        "Good evening! Bring your ideas and your energy. I will bring the robotic power!",
    ],
    "night": [
        "Good night, everyone! It is late, but JetArm is still here for Carpe Diem 2026!",
        "Good night! Thank you for staying with Carpe Diem 2026. Ready to experiment with me?",
        "Good night! I am your robotic co-host, and I hope you enjoyed seizing the day with us.",
        "Good night! Bring your ideas and your energy tomorrow. I will bring the robotic power!",
    ],
    # ---- wake word / sleep command ----
    "wake": [
        "I am awake! Hello, everyone! I am JetArm, your robotic co-host for Carpe Diem 2026!",
        "JetArm is online! Welcome to Carpe Diem 2026. Ready to experiment with me?",
        "Systems online! Hello, everyone! Let us seize the day together!",
    ],
    "ack": [
        "I am awake and listening. Go ahead, everyone!",
        "Yes, I am here! What shall we explore?",
        "Right here, ready for your command!",
    ],
    "sleep": [
        "Okay everyone, it is time for me to rest. Wake me any time by saying hey JetArm. See you at Carpe Diem 2026!",
        "Powering down to save my battery. Say hey JetArm when you need me. Keep seizing the day!",
        "Going to sleep now. Thank you for visiting Carpe Diem 2026. Say hey JetArm to wake me up.",
    ],
    # ---- co-host introduction (Carpe Diem 2026) ----
    "introduce": [
        "Hello everyone! I am JetArm, a robot arm from Hiwonder, and I am your co-host for Carpe Diem 2026. Let us seize the day together!",
        "Hi! My name is JetArm. I can wave, nod, and talk with you, and I am here to make Carpe Diem 2026 a memorable day. Carpe diem, everyone!",
        "Greetings, Carpe Diem 2026! I am JetArm, your robotic co-host. Let us seize the day, build something new, and have fun together!",
    ],
    # ---- guests and agenda (placeholder text: replace with the real names and schedule) ----
    "guests": [
        "Please give a warm welcome to our guests at Carpe Diem 2026! Thank you for sharing your time and ideas with us.",
        "Today we have some very special guests joining Carpe Diem 2026. Let us seize the day and learn from them!",
    ],
    "agenda": [
        "Here is today's agenda for Carpe Diem 2026. Check the schedule board for the times and the rooms.",
        "Today at Carpe Diem 2026 we have talks, demos, and hands-on sessions. Ask a staff member for the full schedule.",
    ],
    # ---- hi jet arm: face greeting (names from the face memory; 'guys' for the others) ----
    "face_known": [
        "Hello {names}! Great to see you at Carpe Diem 2026. Ready to experiment with me?",
        "Hi {names}! Welcome back. Let us seize the day together!",
        "Hello {names}! I remember you. Bring your ideas, and I will bring the robotic power!",
    ],
    "face_mixed": [
        "Hello {names}! And hello guys, welcome to Carpe Diem 2026! Let us seize the day together!",
        "Hi {names}, and hi guys! Great to see you all at Carpe Diem 2026. Ready to experiment?",
        "Hello {names}! Hello guys! Bring your ideas and your energy. I will bring the robotic power!",
    ],
    "face_guys": [
        "Hello guys! Welcome to Carpe Diem 2026. Ready to experiment with me? Let us seize the day!",
        "Hi guys! Great to see you at Carpe Diem 2026. Bring your ideas, and I will bring the robotic power!",
        "Hello guys! I am JetArm, your robotic co-host. Let us seize the day together!",
    ],
    # ===== [OFF] old greeting lines (replaced by the chunked stall message above) - kept for later (remove the leading '#| ' to switch it on) =====
    # |     "hello": [
    # |         "Hello, everyone! I am Jet Arm, reporting for duty! Welcome to Carpe Diem 2026!",
    # "Hi there! Welcome. I am JetArm, and I am happy to see you today.",
    # "Hello and welcome! Thank you for stopping by.",
    # "Hey! You made it! I was getting bored waving at the wall.",
    # "Hello, human! Please enjoy the roadshow, and do not forget to wave back.",
    # |     ],
    # |     "morning": [
    # |         "Good morning! Welcome to Carpe Diem 2026. I hope you have a wonderful day.",
    # |         "Good morning, and welcome! It is great to see you.",
    # |         "Good morning! I have been up since the power switch was flipped. No coffee needed.",
    # |     ],
    # |     "afternoon": [
    # |         "Good afternoon! Welcome to Carpe Diem 2026. Thank you for visiting.",
    # |         "Good afternoon, and welcome! I hope you are enjoying the event.",
    # |         "Good afternoon! Perfect time for a visit, and I promise my jokes are fresh.",
    # |     ],
    # |     "evening": [
    # |         "Good evening! Welcome, and thank you for joining us.",
    # |         "Good evening, and welcome! The roadshow is always better when you are here.",
    # |         "Good evening! I hope your day was good. Mine was full of waving.",
    # |     ],
    # |     "night": [
    # |         "Good night! It is late, but I am still here to greet you. Welcome!",
    # |         "Good night, and welcome! Even robots stay up late for good company.",
    # |         "Good night! Thank you for visiting. Sleep well when you get home.",
    # |     ],
    # ===== [OFF] how are you / name / thanks / goodbye answers - kept for later (remove the leading '#| ' to switch it on) =====
    # |     "how_are_you": [
    # |         "I am running at full power, thank you for asking. How are you today?",
    # |         "Feeling electric! My battery is happy and my servos are warmed up. How are you?",
    # |         "I am great! No bugs today, which is rare. How about you?",
    # |         "Better now that you asked. Most people just say hi and walk away.",
    # |     ],
    # |     "name": [
    # |         "My name is JetArm. I am a robotic arm, powered by a Jetson Orin Nano.",
    # |         "I am JetArm! Please do not call me Arm, I have a full name.",
    # |         "They call me JetArm. Short for Jet, plus Arm. Very creative, I know.",
    # |     ],
    # |     "thanks": [
    # |         "You are most welcome!",
    # |         "My pleasure. Happy to help.",
    # |         "Anytime! Being helpful is literally my job description.",
    # |         "No problem! Thank you for being such a nice audience.",
    # |     ],
    # |     "bye": [
    # |         "Goodbye! Thank you for visiting. Have a great day.",
    # |         "Thank you for stopping by. See you again soon!",
    # |         "Bye bye! Do not be a stranger. Come back and say hi.",
    # |         "Goodbye! I will keep waving until you are out of sight.",
    # |     ],
    "what_can_you_do": [
        "I can greet you, wave, nod, and shake my head. I can even correct you if you say the wrong greeting for the time of day. Go on, try it!",
        "Say hey JetArm to wake me up, and JetArm sleep to send me to bed. I am a very low maintenance member of the Carpe Diem 2026 team.",
        "I am a Hiwonder JetArm, running on a Jetson Orin Nano, here to show Carpe Diem 2026 what a robotic arm with a little AI can do.",
        "Ask me if I am a robot. I promise to be completely honest. Eventually.",
        # |         "I can wave, nod, shake my head, tell jokes, sing, and tell the time. I cannot do your homework though. I checked.",
        "Fun fact: I move using servo motors, small motors that know exactly how far to turn. I can wave all day without getting tired. Unlike you after a long day.",
        # |         "I can listen, talk, and dance a little. My dance moves are limited to one joint at a time. Very retro.",
        "I think with a Jetson Orin Nano, a tiny computer made for artificial intelligence. It is small, but so is my ego.",
        # |         "I can tell jokes, sing songs, and answer questions. I cannot make coffee, but I am working on my attitude.",
        "Fact: I can hear you without the internet. My ears work offline, so no wifi drama today.",
        "I greet people all day long. Basically I am a very polite door that does not open.",
        # |         "I can tell you the time, the date, and when you said the wrong greeting. I will correct you. Nicely. Mostly.",
        # |         "Ask me for a joke, a song, or the time. I also accept compliments. Those are my favourite.",
        "Fact: robot arms like me are used in factories to pick, place, and assemble things. Today, my job is to pick up your mood.",
    ],
    # ===== [OFF] who made you / how old are you answers - kept for later (remove the leading '#| ' to switch it on) =====
    # |     "who_made_you": [
    # |         "Hiwonder built my body, and the people at this stall taught me to talk. So basically I have a lot of parents, and no pocket money.",
    # |         "Fact: my hardware is a JetArm kit from Hiwonder. My jokes are homemade. Please blame the humans.",
    # |         "Some very smart humans put me together, screw by screw. I am told it took patience and many cups of coffee.",
    # |         "My body came from Hiwonder, my brain is a Jetson computer, and my personality is entirely the fault of the team here.",
    # |         "I was made by humans, which explains why I am a little dramatic.",
    # |         "Engineers built my body and wrote my code. They say I am a work in progress. Just like everyone, to be fair.",
    # |         "Fact: I use ROS two, a popular toolkit that robots use to talk to their motors. It is basically my nervous system.",
    # |         "A team of humans made me. I did not get a say, but honestly, I think they did a great job.",
    # |     ],
    # |     "how_old": [
    # |         "In robot years I am brand new. In human years, I am still waiting for my first birthday cake.",
    # |         "I do not count my age. I count my battery percentage. That is my real birthday worry.",
    # |         "Old enough to wave, young enough to still be cool. Do not ask for my ID.",
    # |         "I was switched on today, so I am just a few hours old. Very energetic baby.",
    # |         "Fact: robot arms have worked in factories since nineteen sixty one, so my relatives are older than my jokes.",
    # |         "I am as old as my last software update.",
    # |         "Old enough to know better, young enough to ignore it.",
    # |         "My age is a secret. Robots also do not like that question. Just kidding, I have no feelings about it.",
    # |     ],
    "robot": [
        (
            "No, I am not a robot!",
            "Haha, just kidding! Yes, I am a robot. Not a human like you.",
        ),
        (
            "Robot? Me? Never! I am totally human.",
            "Okay okay, you caught me. I am a robot, and proud of it. You are the human here.",
        ),
        (
            "Absolutely not. I am just a very tall person.",
            "Fine, the truth. I am a robot. Beep boop. You are the human, and a very nice one.",
        ),
        (
            "No no no, I am not a robot.",
            "Yes, it is a fact. I am a robot, made of metal and code, not a human like you.",
        ),
        (
            "Me, a robot? No way!",
            "Okay, I admit it. Yes, I am a robot. And you, my friend, are a human. Humans are cool too.",
        ),
        (
            "I am not a robot. I am a toaster with ambition.",
            "Alright, fine. I am a robot. No bread involved.",
        ),
    ],
    # ===== [OFF] compliment, singing, Simon Says, crowd meter and time answers - kept for later (remove the leading '#| ' to switch it on) =====
    # |     "compliment": [
    # |         "Aww, thank you! My cooling fan is blushing.",
    # |         "You are too kind. I will remember this the next time someone says my jokes are bad.",
    # |         "Thank you! You have excellent taste, for a human.",
    # |         "Stop it, you are making my servos wiggle.",
    # |         "I know, right? But you are pretty cool yourself.",
    # |         "Compliment accepted and saved to my happy memory.",
    # |         "Thanks! I would blush, but I only have metal.",
    # |         "That just made my day. Battery level, one hundred percent happy.",
    # |     ],
    # |     "sing": [
    # |         "Jet, jet, jet arm. I wave my arm with charm. Hello, hello, to you. I am a robot, and I am cool too. La la la!",
    # |         "I am a little robot, standing by the stall. I wave hello to everyone, the big ones and the small. Beep boop beep, la la la!",
    # |         "Servo, servo, turn around. Swing it left, and swing it right. Roadshow day is here, and everything is bright!",
    # |         "Oh, roadshow, roadshow, so much fun today. Robots and people, side by side. Clap your hands, hip hip hooray!",
    # |         "Zero, one, zero, one, I am a robot having fun. Ones and zeros all day long, this is my robot song!",
    # |     ],
    # |     "simon_intro": [
    # |         "Let us play Simon Says! Watch my arm carefully, then say the moves in the same order. Say left, right, up, or down. Or use the keys W, A, S, D.",
    # |         "Game time! I will move my arm, and you repeat the moves in order. Say left, right, up, or down. Keyboard players, use W A S D.",
    # |     ],
    # |     "simon_watch": ["Watch carefully!", "Eyes on the arm!", "Ready? Watch closely.", "Here we go. No blinking!"],
    # |     "simon_turn": ["Your turn!", "Now you!", "Go ahead, show me what you remember.", "Over to you!"],
    # |     "simon_right": [
    # |         "Perfect! You are good at this.",
    # |         "Correct! My circuits are impressed.",
    # |         "Yes! Nailed it.",
    # |         "Exactly right! Let us make it harder.",
    # |     ],
    # {seq} = the moves, for example "left, up, up"
    # |     "simon_wrong": [
    # |         "Oops! Not quite. The moves were {seq}.",
    # |         "So close! It was {seq}.",
    # |         "Beep boop, wrong answer. The moves were {seq}.",
    # |         "Ouch. I moved {seq}. Let us try again.",
    # |     ],
    # |     "simon_win": [
    # |         "You beat me! You finished all {rounds} rounds. You have a better memory than my hard drive.",
    # |         "Incredible! All {rounds} rounds complete. I bow to you, human.",
    # |     ],
    # |     "simon_lose": [
    # |         "Game over! You got {score} rounds right. Not bad for a human.",
    # |         "That is the game! You reached {score} rounds. Come back and beat your record.",
    # |         "Game over. You scored {score}. Do not worry, even robots forget sometimes.",
    # |     ],
    # |     "crowd_intro": [
    # |         "Let us measure your crowd energy! When I say go, make as much noise as you can. The louder you are, the higher my arm goes.",
    # |         "Time for the noise test! Shout, clap, cheer. The louder you are, the higher I rise.",
    # |     ],
    # {score} = 0-100
    # |     "crowd_low": [
    # |         "Hmm, {score} out of one hundred. Is everyone asleep? Let us try again, louder this time.",
    # |         "Only {score}. I have heard louder libraries.",
    # |     ],
    # |     "crowd_mid": [
    # |         "Not bad! Your energy score is {score}. I think you can do better.",
    # |         "{score} out of one hundred. Warming up nicely.",
    # |     ],
    # |     "crowd_high": [
    # |         "Nice noise! Your crowd energy is {score} out of one hundred.",
    # |         "Great energy! {score} points. My microphone is still ringing.",
    # |     ],
    # |     "crowd_max": [
    # |         "Wow! {score} out of one hundred! That was deafening, in the best way.",
    # |         "Incredible! {score} points! I felt that in my servos.",
    # |     ],
    # |     "crowd_record": ["That is a new record for today!", "New high score! Everyone give yourselves a hand."],
    # Templates: {t} = time, {d} = date
    # |     "time": [
    # |         "It is {t}, India time. Today is {d}.",
    # |         "My clock says {t}. The date is {d}.",
    # |         "The time is {t} on {d}. Time flies when you are having fun.",
    # |         "It is {t}, {d}. Do not be late for the next stall!",
    # |         "Right now it is {t}. Today is {d}. I never need a watch, I am built in.",
    # |     ],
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
