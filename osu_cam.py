"""OsuCam — an osu!-style rhythm/aim game played with your hands via webcam.

Circles spawn on the mirrored camera feed with a shrinking approach ring.
Move your index fingertip into a circle as the ring closes in on it:
the closer to the moment the ring meets the circle, the better the grade.

Controls:
    Q / ESC  quit
    F        toggle fullscreen
    R        restart after game over
"""

import math
import random
import sys
import threading
import time

import cv2
import numpy as np

WINDOW_NAME = "OsuCam"

# --- Gameplay tuning ---------------------------------------------------------
CIRCLE_RADIUS = 55
APPROACH_SCALE = 3.2          # approach ring starts at radius * this
HIT_EARLY = 0.72              # earliest ring progress at which a touch counts
PERFECT_WINDOW = 0.09         # |progress - 1| below this => Perfect
MISS_GRACE = 0.18             # progress past 1.0 before the circle is a miss
BASE_SPAWN_INTERVAL = 1.5     # seconds between spawns at the start
MIN_SPAWN_INTERVAL = 0.55
BASE_APPROACH_TIME = 1.9      # seconds for the ring to close at the start
MIN_APPROACH_TIME = 1.0
HUD_HEIGHT = 90
MAX_HP = 100

PERFECT_SCORE = 300
GOOD_SCORE = 100
LEVEL_TIME = 20.0                # seconds of (ramped) play per difficulty level;
                                 # hit scores are multiplied by the level, Tetris-style
DETECT_WIDTH = 480               # frame width fed to the landmark model
HIT_PAD = 12                     # extra hit tolerance (px) — the cursor dot has
                                 # size too, so rim grazes should count
RESTART_HOLD = 1.2               # seconds to dwell on the restart button
RESTART_BTN_RADIUS = 75

# Circles only spawn inside this inset playfield. Near the frame edges the
# hand is partially out of the camera's view and MediaPipe loses tracking,
# so edge circles feel laggy/unhittable. Bottom inset is largest because the
# palm hangs below the fingertip cursor.
PLAYFIELD_SIDE = 0.14            # fraction of width inset on left/right
PLAYFIELD_BOTTOM = 0.82          # circles stay above this fraction of height

# Reach calibration: during every 3-2-1 countdown a pose model watches the
# player in the background and computes their comfortable reach from body
# geometry (shoulder position + arm length). Circles then spawn only inside
# that box. The closest person to the camera (largest shoulder span) is the
# player. If no body is seen, the previous reach (or full playfield) is kept.
COUNTDOWN_TIME = 5.0
CAL_PAD = 40                     # px of slack added around the estimated reach
CAL_MIN_W = 250                  # estimates smaller than this are ignored
CAL_MIN_H = 180

# Special bonus circles: (multiplier, share among specials, approach-time
# factor). Bigger bonus = rarer + faster-closing ring. Shown as an "x2"/"x10"
# label inside the circle.
BONUS_CHANCE = 0.12              # chance a spawn is a bonus circle
BONUS_TIERS = [(2, 0.50, 0.80), (3, 0.28, 0.65), (4, 0.16, 0.55), (10, 0.06, 0.40)]
MIN_BONUS_APPROACH = 0.55        # floor (s) so even x10 stays humanly hittable


def seg_dist(p, a, b):
    """Distance from point p to line segment a-b."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.dist(p, a)
    t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.dist(p, (ax + t * dx, ay + t * dy))

# BGR palette the circles cycle through
PALETTE = [
    (196, 77, 255),   # osu pink
    (255, 178, 66),   # sky blue
    (96, 220, 130),   # green
    (66, 140, 255),   # orange
]

CURSOR_COLORS = {"Left": (255, 220, 80), "Right": (140, 90, 255)}


# --- High score persistence ---------------------------------------------------
def score_file():
    import os

    if sys.platform == "win32":
        base = os.environ.get("APPDATA", os.path.expanduser("~"))
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME",
                              os.path.expanduser("~/.local/share"))
    folder = os.path.join(base, "OsuCam")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "highscore.json")


def load_high_score():
    import json

    try:
        with open(score_file(), encoding="utf-8") as f:
            return int(json.load(f).get("high_score", 0))
    except (OSError, ValueError):
        return 0


def save_high_score(score):
    import json

    try:
        with open(score_file(), "w", encoding="utf-8") as f:
            json.dump({"high_score": int(score)}, f)
    except OSError:
        pass  # missing the save is better than crashing the game


# --- Sounds (generated, no asset files) --------------------------------------
def build_sounds():
    """Synthesize hit/miss tones with numpy; returns dict of pygame Sounds."""
    import pygame

    try:
        pygame.mixer.pre_init(44100, -16, 2, 256)
        pygame.mixer.init()
    except pygame.error:
        return {}

    sr = 44100

    def tone(freqs, ms, vol=0.45):
        n = int(sr * ms / 1000)
        t = np.linspace(0, ms / 1000, n, endpoint=False)
        wave = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
        attack = np.minimum(1.0, np.linspace(0, 1, n) * 25)
        decay = np.linspace(1, 0, n) ** 2
        audio = (wave * attack * decay * vol * 32767).astype(np.int16)
        stereo = np.ascontiguousarray(np.column_stack([audio, audio]))
        return pygame.sndarray.make_sound(stereo)

    return {
        "perfect": tone([880, 1320], 130),
        "bonus": tone([880, 1320, 1760], 180),
        "good": tone([660], 110),
        "miss": tone([150, 110], 250, vol=0.35),
        "count": tone([440], 90, vol=0.3),
        "go": tone([880], 200, vol=0.4),
    }


# --- Game objects -------------------------------------------------------------
class Circle:
    def __init__(self, pos, spawn_time, approach_time, color, bonus=1):
        self.pos = pos
        self.spawn_time = spawn_time
        self.approach_time = approach_time
        self.color = color
        self.bonus = bonus

    def progress(self, now):
        return (now - self.spawn_time) / self.approach_time

    def ring_radius(self, now):
        p = min(self.progress(now), 1.0)
        return CIRCLE_RADIUS * (APPROACH_SCALE - (APPROACH_SCALE - 1.0) * p)


class Effect:
    """Short-lived visual: hit burst ring + floating judgment text."""

    def __init__(self, pos, text, color, t0):
        self.pos = pos
        self.text = text
        self.color = color
        self.t0 = t0
        self.duration = 0.7

    def draw(self, frame, now):
        a = (now - self.t0) / self.duration
        if a >= 1.0:
            return False
        r = int(CIRCLE_RADIUS * (1.0 + a * 1.2))
        fade = 1.0 - a
        color = tuple(int(c * fade) for c in self.color)
        cv2.circle(frame, self.pos, r, color, 2, cv2.LINE_AA)
        tx = (self.pos[0] - 60, self.pos[1] - CIRCLE_RADIUS - 10 - int(a * 40))
        cv2.putText(frame, self.text, tx, cv2.FONT_HERSHEY_DUPLEX,
                    0.9, color, 2, cv2.LINE_AA)
        return True


class Game:
    START, COUNTDOWN, PLAYING, GAME_OVER = range(4)

    def __init__(self, sounds):
        self.sounds = sounds
        self.reach = None       # (x0, y0, x1, y1) traced envelope; survives reset
        self.ramp = 1.0         # difficulty-ramp speed; >1 for small reach areas
        self.high_score = load_high_score()
        self.reset()

    def reset(self):
        self.state = Game.START
        self.circles = []
        self.effects = []
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.hp = MAX_HP
        self.play_start = 0.0
        self.next_spawn = 0.0
        self.countdown_start = 0.0
        self.last_count_beep = -1
        self.color_i = 0
        self.hold = {"restart": None}  # dwell-button timers
        self.cal_box = None      # latest pose-estimated reach box (live display)
        self.cal_samples = []    # reach boxes collected during the countdown
        self.new_record = False
        self.end_level = 1       # level reached when the run ended

    def play_sound(self, name):
        snd = self.sounds.get(name)
        if snd:
            snd.play()

    # --- difficulty ramp ---
    def elapsed(self, now):
        # ramp > 1 makes the difficulty clock tick faster (small reach areas)
        return (now - self.play_start) * self.ramp

    def spawn_interval(self, now):
        return max(MIN_SPAWN_INTERVAL, BASE_SPAWN_INTERVAL - self.elapsed(now) * 0.012)

    def approach_time(self, now):
        return max(MIN_APPROACH_TIME, BASE_APPROACH_TIME - self.elapsed(now) * 0.010)

    def max_circles(self, now):
        return min(4, 1 + int(self.elapsed(now) // 15))

    def level(self, now):
        return 1 + int(self.elapsed(now) // LEVEL_TIME)

    # --- state transitions ---
    def start_countdown(self, now):
        self.state = Game.COUNTDOWN
        self.countdown_start = now
        self.last_count_beep = -1
        self.cal_box = None
        self.cal_samples = []

    def start_playing(self, now):
        self.state = Game.PLAYING
        self.play_start = now
        self.next_spawn = now + 0.5

    @staticmethod
    def _median_box(samples):
        """Element-wise median of collected boxes; robust to outlier frames."""
        if not samples:
            return None
        mid = len(samples) // 2
        return tuple(sorted(box[i] for box in samples)[mid] for i in range(4))

    @staticmethod
    def default_bounds(w, h):
        x_min = int(w * PLAYFIELD_SIDE) + CIRCLE_RADIUS
        return (x_min, w - x_min, HUD_HEIGHT + CIRCLE_RADIUS + 20,
                int(h * PLAYFIELD_BOTTOM) - CIRCLE_RADIUS)

    def spawn_bounds(self, w, h):
        x_min, x_max, y_min, y_max = self.default_bounds(w, h)
        if self.reach is not None:
            # constrain to the player's traced reach (plus a little slack),
            # but never beyond the edge-safety margins above
            rx0, ry0, rx1, ry1 = self.reach
            cx_min = max(x_min, int(rx0) - CAL_PAD)
            cx_max = min(x_max, int(rx1) + CAL_PAD)
            cy_min = max(y_min, int(ry0) - CAL_PAD)
            cy_max = min(y_max, int(ry1) + CAL_PAD)
            if cx_max - cx_min >= CIRCLE_RADIUS and cy_max - cy_min >= CIRCLE_RADIUS:
                return cx_min, cx_max, cy_min, cy_max
        return x_min, x_max, y_min, y_max

    def compute_ramp(self, w, h):
        """Smaller reachable area -> faster difficulty ramp (sqrt-scaled)."""
        dx0, dx1, dy0, dy1 = self.default_bounds(w, h)
        sx0, sx1, sy0, sy1 = self.spawn_bounds(w, h)
        full = max((dx1 - dx0) * (dy1 - dy0), 1)
        area = max((sx1 - sx0) * (sy1 - sy0), 1)
        return min(2.5, max(1.0, math.sqrt(full / area)))

    def spawn_circle(self, now, w, h):
        x_min, x_max, y_min, y_max = self.spawn_bounds(w, h)
        for _ in range(40):
            x = random.randint(x_min, x_max)
            y = random.randint(y_min, y_max)
            if all(math.dist((x, y), c.pos) > CIRCLE_RADIUS * 2.6 for c in self.circles):
                break
        color = PALETTE[self.color_i % len(PALETTE)]
        self.color_i += 1

        bonus, approach = 1, self.approach_time(now)
        if random.random() < BONUS_CHANCE:
            roll, cum = random.random(), 0.0
            for mult, share, speed in BONUS_TIERS:
                cum += share
                if roll <= cum:
                    bonus = mult
                    approach = max(MIN_BONUS_APPROACH, approach * speed)
                    break
        self.circles.append(Circle((x, y), now, approach, color, bonus))

    # --- scoring ---
    def register_hit(self, circle, now):
        p = circle.progress(now)
        if abs(p - 1.0) <= PERFECT_WINDOW:
            base, text, sound = PERFECT_SCORE, "PERFECT!", "perfect"
            self.hp = min(MAX_HP, self.hp + 4)
        else:
            base, text, sound = GOOD_SCORE, "GOOD", "good"
            self.hp = min(MAX_HP, self.hp + 2)
        if circle.bonus > 1:
            text += f" x{circle.bonus}"
            sound = "bonus"
        self.score += int(base * circle.bonus * self.level(now)
                          * (1.0 + 0.05 * self.combo))
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)
        self.effects.append(Effect(circle.pos, text, circle.color, now))
        self.play_sound(sound)

    def register_miss(self, circle, now):
        self.combo = 0
        self.hp -= 12
        self.effects.append(Effect(circle.pos, "MISS", (80, 80, 230), now))
        self.play_sound("miss")
        if self.hp <= 0:
            self.hp = 0
            self.state = Game.GAME_OVER
            self.end_level = self.level(now)
            if self.score > self.high_score:
                self.high_score = self.score
                self.new_record = True
                save_high_score(self.score)
                self.play_sound("bonus")

    # --- per-frame update ---
    def update(self, now, cursors, w, h, pose_box=None):
        if self.state == Game.START:
            if cursors:
                self.start_countdown(now)
            return

        if self.state == Game.COUNTDOWN:
            # reach calibration runs in the background of every countdown
            if pose_box is not None:
                self.cal_samples.append(pose_box)
                self.cal_box = pose_box
            t = now - self.countdown_start
            n = int(t)
            if n != self.last_count_beep and n < COUNTDOWN_TIME:
                self.last_count_beep = n
                self.play_sound("count")
            if t >= COUNTDOWN_TIME:
                box = self._median_box(self.cal_samples)
                if (box and box[2] - box[0] >= CAL_MIN_W
                        and box[3] - box[1] >= CAL_MIN_H):
                    self.reach = box
                    self.ramp = self.compute_ramp(w, h)
                # nobody detected -> keep the previous reach (or full field)
                self.play_sound("go")
                self.start_playing(now)
            return

        if self.state == Game.GAME_OVER:
            # dwell button: hold a fingertip on it for RESTART_HOLD seconds
            for name, (bx, by, br) in self.gameover_buttons(w, h).items():
                inside = any(math.dist((cx, cy), (bx, by)) <= br
                             for cx, cy, *_ in cursors)
                if not inside:
                    self.hold[name] = None
                elif self.hold[name] is None:
                    self.hold[name] = now
                elif now - self.hold[name] >= RESTART_HOLD:
                    self.play_sound("go")
                    self.reset()
                    break
            return

        if self.state != Game.PLAYING:
            return

        # spawn
        if now >= self.next_spawn and len(self.circles) < self.max_circles(now):
            self.spawn_circle(now, w, h)
            self.next_spawn = now + self.spawn_interval(now)

        # hits — swept along the cursor's motion so fast swipes still connect
        for cx, cy, px, py, _label in cursors:
            for circle in self.circles:
                p = circle.progress(now)
                if p < HIT_EARLY:
                    continue
                if seg_dist(circle.pos, (px, py), (cx, cy)) <= CIRCLE_RADIUS + HIT_PAD:
                    self.register_hit(circle, now)
                    self.circles.remove(circle)
                    break

        # timeouts
        for circle in list(self.circles):
            if circle.progress(now) > 1.0 + MISS_GRACE:
                self.circles.remove(circle)
                self.register_miss(circle, now)

    @staticmethod
    def gameover_buttons(w, h):
        return {"restart": (w // 2, int(h * 0.78), RESTART_BTN_RADIUS)}

    # --- drawing ---
    def draw(self, frame, now, cursors):
        h, w = frame.shape[:2]

        for circle in self.circles:
            p = circle.progress(now)
            # circle body: solid fill with a white edge
            cv2.circle(frame, circle.pos, CIRCLE_RADIUS, circle.color, -1, cv2.LINE_AA)
            cv2.circle(frame, circle.pos, CIRCLE_RADIUS, (255, 255, 255), 3, cv2.LINE_AA)
            if circle.bonus > 1:
                # multiplier label inside; dark outline keeps it readable
                label = f"x{circle.bonus}"
                size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)[0]
                org = (circle.pos[0] - size[0] // 2, circle.pos[1] + size[1] // 2)
                cv2.putText(frame, label, org, cv2.FONT_HERSHEY_DUPLEX,
                            1.1, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, label, org, cv2.FONT_HERSHEY_DUPLEX,
                            1.1, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, circle.pos, CIRCLE_RADIUS - 8, (255, 255, 255), 2,
                           cv2.LINE_AA)
            # approach ring
            ring = int(circle.ring_radius(now))
            ring_color = circle.color if p < 1.0 else (90, 90, 255)
            cv2.circle(frame, circle.pos, ring, ring_color, 2, cv2.LINE_AA)

        self.effects = [e for e in self.effects if e.draw(frame, now)]
        lv = self.level(now) if self.state == Game.PLAYING else None
        self.draw_hud(frame, w, lv)

        if self.state == Game.START:
            self.center_text(frame, "Show your hand to start", 1.2)
        elif self.state == Game.COUNTDOWN:
            n = int(COUNTDOWN_TIME) - int(now - self.countdown_start)
            self.center_text(frame, str(max(n, 1)), 4.0)
        elif self.state == Game.GAME_OVER:
            dark = frame.copy()
            cv2.rectangle(dark, (0, 0), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(dark, 0.6, frame, 0.4, 0, frame)
            self.center_text(frame, "GAME OVER", 2.0, dy=-140)
            self.center_text(frame,
                             f"Score {self.score}   Max combo {self.max_combo}x"
                             f"   Level {self.end_level}",
                             1.0, dy=-80)
            if self.new_record:
                self.center_text(frame, "NEW HIGH SCORE!", 1.3, dy=-25,
                                 color=(80, 220, 255))
            else:
                self.center_text(frame, f"Score to beat: {self.high_score}",
                                 0.9, dy=-25, color=(190, 190, 190))
            for name, (bx, by, br) in self.gameover_buttons(w, h).items():
                self.draw_dwell_button(frame, now, (bx, by, br),
                                       "RESTART", self.hold[name])
            hint = "hold your finger on the button"
            hsize = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
            by = int(h * 0.78) + RESTART_BTN_RADIUS + 35
            cv2.putText(frame, hint, ((w - hsize[0]) // 2, by),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (190, 190, 190), 1, cv2.LINE_AA)

        # cursors last so they stay visible on top of overlays
        for cx, cy, px, py, label in cursors:
            color = CURSOR_COLORS.get(label, (255, 255, 255))
            cv2.line(frame, (px, py), (cx, cy), color, 3, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 12, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 20, color, 2, cv2.LINE_AA)

    @staticmethod
    def draw_dwell_button(frame, now, button, label, hold_start):
        bx, by, br = button
        cv2.circle(frame, (bx, by), br, (55, 45, 45), -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), br, (200, 200, 200), 2, cv2.LINE_AA)
        if hold_start is not None:
            frac = min(1.0, (now - hold_start) / RESTART_HOLD)
            cv2.ellipse(frame, (bx, by), (br, br), -90, 0, 360 * frac,
                        (120, 220, 255), 8, cv2.LINE_AA)
        scale = 0.8
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, scale, 2)[0]
        if size[0] > br * 1.8:  # shrink long labels to fit the circle
            scale *= br * 1.8 / size[0]
            size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, scale, 2)[0]
        cv2.putText(frame, label, (bx - size[0] // 2, by + size[1] // 2),
                    cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)

    def draw_hud(self, frame, w, level=None):
        cv2.rectangle(frame, (0, 0), (w, HUD_HEIGHT), (25, 20, 20), -1)
        cv2.putText(frame, f"SCORE {self.score}", (20, 38),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        if level is not None:
            cv2.putText(frame, f"LV {level}", (280, 76),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (140, 255, 190), 2, cv2.LINE_AA)
        # arcade-style HI score, top center; ticks up live once you pass it
        hi = max(self.high_score, self.score)
        hi_color = (80, 220, 255) if self.score >= hi > 0 else (170, 170, 170)
        hi_text = f"HI {hi}"
        size = cv2.getTextSize(hi_text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)[0]
        cv2.putText(frame, hi_text, ((w - size[0]) // 2, 38),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, hi_color, 2, cv2.LINE_AA)
        if self.combo > 1:
            cv2.putText(frame, f"{self.combo}x", (20, 76),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (120, 220, 255), 2, cv2.LINE_AA)
        # HP bar
        bar_w = 320
        x0 = w - bar_w - 20
        cv2.rectangle(frame, (x0, 30), (x0 + bar_w, 56), (70, 70, 70), -1)
        fill = int(bar_w * self.hp / MAX_HP)
        hp_color = (80, 200, 80) if self.hp > 35 else (60, 60, 240)
        cv2.rectangle(frame, (x0, 30), (x0 + fill, 56), hp_color, -1)
        cv2.rectangle(frame, (x0, 30), (x0 + bar_w, 56), (200, 200, 200), 2)
        cv2.putText(frame, "HP", (x0 - 50, 52),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def center_text(frame, text, scale, dy=0, color=(255, 255, 255)):
        h, w = frame.shape[:2]
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 3)[0]
        org = ((w - size[0]) // 2, (h + size[1]) // 2 + dy)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_DUPLEX,
                    scale, color, 3, cv2.LINE_AA)


# --- Hand tracking ------------------------------------------------------------
MODEL_FILE = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
POSE_MODEL_FILE = "pose_landmarker_lite.task"
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")


def ensure_file(filename, url):
    import os
    import urllib.request

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [here]
    if getattr(sys, "_MEIPASS", None):        # PyInstaller onefile extraction dir
        candidates.insert(0, sys._MEIPASS)
    if getattr(sys, "frozen", False):         # next to the built executable
        candidates.insert(0, os.path.dirname(sys.executable))
    for base in candidates:
        path = os.path.join(base, filename)
        if os.path.exists(path):
            return path

    path = os.path.join(here, filename)
    print(f"Downloading {filename} from\n  {url}")
    urllib.request.urlretrieve(url, path)
    print("Done.")
    return path


def ensure_model():
    return ensure_file(MODEL_FILE, MODEL_URL)


def ensure_pose_model():
    return ensure_file(POSE_MODEL_FILE, POSE_MODEL_URL)


class HandTracker:
    """Wraps MediaPipe HandLandmarker; returns smoothed index-fingertip cursors.

    Cursors are (x, y, prev_x, prev_y, label) — the previous position enables
    swept hit detection so fast swipes can't tunnel through circles.
    Smoothing is adaptive: strong when the hand is still (kills jitter),
    nearly zero when it moves fast (kills lag). A hand that drops out of
    detection keeps its cursor alive for GRACE seconds so momentary losses
    (motion blur, edge of frame) don't interrupt play.

    Inference runs asynchronously (LIVE_STREAM mode) on MediaPipe's own
    thread: cursors() never blocks on the model, it submits the current frame
    and reads the newest completed result, so the render loop runs at full
    camera rate regardless of inference time.
    """

    GRACE = 0.35  # seconds a lost hand's cursor survives

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self.mp = mp
        self._lock = threading.Lock()
        self._latest = None  # newest completed detection result
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.4,
            result_callback=self._on_result,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.tracks = []  # [{x, y, px, py, label, seen}]
        self.last_ts = 0

    def _on_result(self, result, output_image, timestamp_ms):
        with self._lock:
            self._latest = result

    def cursors(self, frame_bgr):
        """Returns list of (x, y, prev_x, prev_y, label) in frame pixel coords."""
        h, w = frame_bgr.shape[:2]
        scale = DETECT_WIDTH / w
        small = cv2.resize(frame_bgr, (DETECT_WIDTH, int(h * scale)))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(self.last_ts + 1, int(time.perf_counter() * 1000))
        self.last_ts = ts
        self.landmarker.detect_async(image, ts)  # non-blocking

        with self._lock:
            result = self._latest
        raw = []
        if result is not None:
            for lms, handed in zip(result.hand_landmarks, result.handedness):
                tip = lms[8]  # index fingertip
                label = handed[0].category_name if handed else ""
                raw.append((tip.x * w, tip.y * h, label))

        return self._update_tracks(raw, time.perf_counter())

    def _update_tracks(self, raw, now):
        new_tracks = []
        used = set()
        for x, y, label in raw:
            best_i, best_d = None, 250.0
            for i, tr in enumerate(self.tracks):
                if i in used:
                    continue
                d = math.dist((x, y), (tr["x"], tr["y"]))
                if d < best_d:
                    best_i, best_d = i, d
            if best_i is not None:
                used.add(best_i)
                tr = self.tracks[best_i]
                # adaptive EMA: ~0.7 when still, ~0 once moving > ~100 px/frame
                alpha = max(0.0, 0.7 - best_d / 140)
                nx = tr["x"] * alpha + x * (1 - alpha)
                ny = tr["y"] * alpha + y * (1 - alpha)
                new_tracks.append({"x": nx, "y": ny, "px": tr["x"], "py": tr["y"],
                                   "label": label, "seen": now})
            else:
                new_tracks.append({"x": x, "y": y, "px": x, "py": y,
                                   "label": label, "seen": now})
        # hands that vanished this frame coast at their last position briefly
        for i, tr in enumerate(self.tracks):
            if i not in used and now - tr["seen"] < self.GRACE:
                new_tracks.append({**tr, "px": tr["x"], "py": tr["y"]})
        self.tracks = new_tracks
        return [(int(t["x"]), int(t["y"]), int(t["px"]), int(t["py"]), t["label"])
                for t in new_tracks]

    def close(self):
        self.landmarker.close()


# --- Reach estimation from body pose -------------------------------------------
class ReachEstimator:
    """Estimates the player's reachable area from body landmarks.

    Only runs in the background of the 3-2-1 countdown (then closed to free
    CPU), so every session recalibrates. Among all detected people the closest
    to the camera — largest shoulder span in pixels — is treated as the player.
    """

    # PoseLandmarker indices
    L_SHOULDER, R_SHOULDER = 11, 12
    L_ELBOW, R_ELBOW = 13, 14
    L_WRIST, R_WRIST = 15, 16

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self.mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_pose_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=4,
            min_pose_detection_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.last_ts = 0

    def estimate(self, frame_bgr):
        """Returns the reach box (x0, y0, x1, y1) in pixels, or None."""
        h, w = frame_bgr.shape[:2]
        scale = DETECT_WIDTH / w
        small = cv2.resize(frame_bgr, (DETECT_WIDTH, int(h * scale)))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(self.last_ts + 1, int(time.perf_counter() * 1000))
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)

        best, best_span = None, 0.0
        for lms in result.pose_landmarks:
            span = math.dist((lms[self.L_SHOULDER].x, lms[self.L_SHOULDER].y),
                             (lms[self.R_SHOULDER].x, lms[self.R_SHOULDER].y))
            if span > best_span:
                best, best_span = lms, span
        if best is None:
            return None
        return self._box_from_pose(best, w, h)

    @classmethod
    def _box_from_pose(cls, lms, w, h):
        def pt(i):
            return lms[i].x * w, lms[i].y * h

        ls, rs = pt(cls.L_SHOULDER), pt(cls.R_SHOULDER)
        cx = (ls[0] + rs[0]) / 2
        cy = (ls[1] + rs[1]) / 2
        arm = max(
            math.dist(pt(cls.L_SHOULDER), pt(cls.L_ELBOW))
            + math.dist(pt(cls.L_ELBOW), pt(cls.L_WRIST)),
            math.dist(pt(cls.R_SHOULDER), pt(cls.R_ELBOW))
            + math.dist(pt(cls.R_ELBOW), pt(cls.R_WRIST)),
        )
        half_w = math.dist(ls, rs) / 2 + arm * 1.05
        top = cy - arm * 0.95      # arms comfortably raised
        bottom = cy + arm * 0.75   # arms lowered, without squatting
        return (cx - half_w, top, cx + half_w, bottom)

    def close(self):
        self.landmarker.close()


# --- Keep-awake ---------------------------------------------------------------
class KeepAwake:
    """Stops the OS from sleeping/locking the screen while the game runs.

    Hand-waving at a camera isn't keyboard/mouse input, so the OS idle timer
    still fires mid-game. Released on exit so normal sleep behavior returns.
    """

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002

    def __init__(self):
        self.proc = None
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(
                self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED | self.ES_DISPLAY_REQUIRED)
        elif sys.platform == "darwin":
            import os
            import subprocess
            try:  # ships with macOS; -w ties its lifetime to our process
                self.proc = subprocess.Popen(
                    ["caffeinate", "-d", "-u", "-w", str(os.getpid())])
            except OSError:
                pass

    def release(self):
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
        elif self.proc is not None:
            self.proc.terminate()
            self.proc = None


# --- Camera -------------------------------------------------------------------
class Camera:
    """Grabs frames on a background thread; read() always returns the newest.

    Without this, VideoCapture's internal buffer serves stale frames and the
    whole game runs 2-3 frames behind reality.
    """

    # DirectShow opens much faster on Windows; on macOS/Linux it doesn't exist,
    # so let OpenCV pick the native backend (AVFoundation / V4L2).
    BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

    def __init__(self, index=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(index, self.BACKEND)
        # MJPG: many webcams only reach 30 fps at 720p in MJPG; the default
        # uncompressed mode can silently cap at 10-15 fps
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ok = self.cap.isOpened()
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        if self.ok:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.ok = False
                return
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame

    def release(self):
        self.running = False
        if self.ok:
            self.thread.join(timeout=1.0)
        self.cap.release()


def open_camera(index):
    """Open the requested camera; if it's the default, scan a few others too."""
    camera = Camera(index)
    if camera.ok:
        return camera
    camera.release()
    if index == 0:  # user didn't pick one explicitly — try the next few
        for alt in (1, 2, 3):
            camera = Camera(alt)
            if camera.ok:
                print(f"Camera 0 unavailable; using camera {alt}.")
                return camera
            camera.release()
    hints = [
        f"Could not open camera {index}.",
        "- Close other apps that may be using it (Zoom, Teams, browser tabs).",
        "- Try a different device index: python osu_cam.py --camera 1",
    ]
    if sys.platform == "darwin":
        hints.insert(1, "- macOS: give your terminal Camera access in "
                        "System Settings > Privacy & Security > Camera, "
                        "then restart the terminal.")
    raise SystemExit("\n".join(hints))


# --- Main loop ----------------------------------------------------------------
def main(start_fullscreen=True, camera_index=0):
    camera = open_camera(camera_index)

    keep_awake = KeepAwake()
    sounds = build_sounds()
    game = Game(sounds)
    tracker = HandTracker()
    estimator = None  # pose model; only alive during calibration

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    fullscreen = start_fullscreen
    if fullscreen:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)
    fps = 0.0
    last = time.perf_counter()

    try:
        while True:
            frame = camera.read()
            if frame is None:
                if not camera.ok:
                    break
                cv2.waitKey(5)
                continue
            frame = cv2.flip(frame, 1)  # mirror: selfie view
            now = time.perf_counter()
            fps = fps * 0.9 + (1.0 / max(now - last, 1e-6)) * 0.1
            last = now
            h, w = frame.shape[:2]

            pose_box = None
            if game.state == Game.COUNTDOWN:
                if estimator is None:
                    estimator = ReachEstimator()
                pose_box = estimator.estimate(frame)
            elif estimator is not None:
                estimator.close()
                estimator = None

            cursors = tracker.cursors(frame)
            game.update(now, cursors, w, h, pose_box)
            game.draw(frame, now, cursors)
            cv2.putText(frame, f"{fps:4.0f} fps", (w - 110, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if key == ord("r") and game.state == Game.GAME_OVER:
                game.reset()
    finally:
        keep_awake.release()
        if estimator is not None:
            estimator.close()
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OsuCam — hit circles with your hands")
    parser.add_argument("--windowed", action="store_true",
                        help="start in a normal window instead of fullscreen")
    parser.add_argument("--camera", type=int, default=0, metavar="N",
                        help="camera device index (default 0)")
    parser.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if cli.selftest:  # verify a packaged build without opening the camera
        tracker = HandTracker()
        tracker.close()
        estimator = ReachEstimator()
        estimator.close()
        build_sounds()
        print("selftest ok")
        sys.exit(0)
    main(start_fullscreen=not cli.windowed, camera_index=cli.camera)
