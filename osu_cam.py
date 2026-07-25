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
DETECT_WIDTH = 480               # frame width fed to the landmark model
RESTART_HOLD = 1.2               # seconds to dwell on the restart button
RESTART_BTN_RADIUS = 75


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
        "good": tone([660], 110),
        "miss": tone([150, 110], 250, vol=0.35),
        "count": tone([440], 90, vol=0.3),
        "go": tone([880], 200, vol=0.4),
    }


# --- Game objects -------------------------------------------------------------
class Circle:
    def __init__(self, pos, spawn_time, approach_time, color):
        self.pos = pos
        self.spawn_time = spawn_time
        self.approach_time = approach_time
        self.color = color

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
        self.restart_hold_start = None

    def play_sound(self, name):
        snd = self.sounds.get(name)
        if snd:
            snd.play()

    # --- difficulty ramp ---
    def elapsed(self, now):
        return now - self.play_start

    def spawn_interval(self, now):
        return max(MIN_SPAWN_INTERVAL, BASE_SPAWN_INTERVAL - self.elapsed(now) * 0.012)

    def approach_time(self, now):
        return max(MIN_APPROACH_TIME, BASE_APPROACH_TIME - self.elapsed(now) * 0.010)

    def max_circles(self, now):
        return min(4, 1 + int(self.elapsed(now) // 15))

    # --- state transitions ---
    def start_countdown(self, now):
        self.state = Game.COUNTDOWN
        self.countdown_start = now
        self.last_count_beep = -1

    def start_playing(self, now):
        self.state = Game.PLAYING
        self.play_start = now
        self.next_spawn = now + 0.5

    def spawn_circle(self, now, w, h):
        margin = CIRCLE_RADIUS + 30
        for _ in range(40):
            x = random.randint(margin, w - margin)
            y = random.randint(HUD_HEIGHT + margin, h - margin)
            if all(math.dist((x, y), c.pos) > CIRCLE_RADIUS * 2.6 for c in self.circles):
                break
        color = PALETTE[self.color_i % len(PALETTE)]
        self.color_i += 1
        self.circles.append(Circle((x, y), now, self.approach_time(now), color))

    # --- scoring ---
    def register_hit(self, circle, now):
        p = circle.progress(now)
        if abs(p - 1.0) <= PERFECT_WINDOW:
            base, text, sound = PERFECT_SCORE, "PERFECT!", "perfect"
            self.hp = min(MAX_HP, self.hp + 4)
        else:
            base, text, sound = GOOD_SCORE, "GOOD", "good"
            self.hp = min(MAX_HP, self.hp + 2)
        self.score += int(base * (1.0 + 0.05 * self.combo))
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

    # --- per-frame update ---
    def update(self, now, cursors, w, h):
        if self.state == Game.START:
            if cursors:
                self.start_countdown(now)
            return

        if self.state == Game.COUNTDOWN:
            t = now - self.countdown_start
            n = int(t)
            if n != self.last_count_beep and n < 3:
                self.last_count_beep = n
                self.play_sound("count")
            if t >= 3.0:
                self.play_sound("go")
                self.start_playing(now)
            return

        if self.state == Game.GAME_OVER:
            # dwell-to-restart: hold a fingertip on the button for RESTART_HOLD
            bx, by, br = self.restart_button(w, h)
            inside = any(math.dist((cx, cy), (bx, by)) <= br
                         for cx, cy, *_ in cursors)
            if inside:
                if self.restart_hold_start is None:
                    self.restart_hold_start = now
                elif now - self.restart_hold_start >= RESTART_HOLD:
                    self.play_sound("go")
                    self.reset()
            else:
                self.restart_hold_start = None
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
                if seg_dist(circle.pos, (px, py), (cx, cy)) <= CIRCLE_RADIUS:
                    self.register_hit(circle, now)
                    self.circles.remove(circle)
                    break

        # timeouts
        for circle in list(self.circles):
            if circle.progress(now) > 1.0 + MISS_GRACE:
                self.circles.remove(circle)
                self.register_miss(circle, now)

    @staticmethod
    def restart_button(w, h):
        return w // 2, int(h * 0.78), RESTART_BTN_RADIUS

    # --- drawing ---
    def draw(self, frame, now, cursors):
        h, w = frame.shape[:2]

        for circle in self.circles:
            p = circle.progress(now)
            # circle body: dark fill, colored edge, white inner ring
            overlay_color = tuple(int(c * 0.35) for c in circle.color)
            cv2.circle(frame, circle.pos, CIRCLE_RADIUS, overlay_color, -1, cv2.LINE_AA)
            cv2.circle(frame, circle.pos, CIRCLE_RADIUS, circle.color, 4, cv2.LINE_AA)
            cv2.circle(frame, circle.pos, CIRCLE_RADIUS - 8, (255, 255, 255), 2, cv2.LINE_AA)
            # approach ring
            ring = int(circle.ring_radius(now))
            ring_color = circle.color if p < 1.0 else (90, 90, 255)
            cv2.circle(frame, circle.pos, ring, ring_color, 2, cv2.LINE_AA)

        self.effects = [e for e in self.effects if e.draw(frame, now)]
        self.draw_hud(frame, w)

        if self.state == Game.START:
            self.center_text(frame, "Show your hand to start", 1.2)
        elif self.state == Game.COUNTDOWN:
            n = 3 - int(now - self.countdown_start)
            self.center_text(frame, str(max(n, 1)), 4.0)
        elif self.state == Game.GAME_OVER:
            dark = frame.copy()
            cv2.rectangle(dark, (0, 0), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(dark, 0.6, frame, 0.4, 0, frame)
            self.center_text(frame, "GAME OVER", 2.0, dy=-100)
            self.center_text(frame, f"Score {self.score}   Max combo {self.max_combo}x",
                             1.0, dy=-40)
            self.draw_restart_button(frame, now, w, h)

        # cursors last so they stay visible on top of overlays
        for cx, cy, px, py, label in cursors:
            color = CURSOR_COLORS.get(label, (255, 255, 255))
            cv2.line(frame, (px, py), (cx, cy), color, 3, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 12, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 20, color, 2, cv2.LINE_AA)

    def draw_restart_button(self, frame, now, w, h):
        bx, by, br = self.restart_button(w, h)
        cv2.circle(frame, (bx, by), br, (55, 45, 45), -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), br, (200, 200, 200), 2, cv2.LINE_AA)
        if self.restart_hold_start is not None:
            frac = min(1.0, (now - self.restart_hold_start) / RESTART_HOLD)
            cv2.ellipse(frame, (bx, by), (br, br), -90, 0, 360 * frac,
                        (120, 220, 255), 8, cv2.LINE_AA)
        size = cv2.getTextSize("RESTART", cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)[0]
        cv2.putText(frame, "RESTART", (bx - size[0] // 2, by + size[1] // 2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        hint = "hold your finger on the button"
        hsize = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
        cv2.putText(frame, hint, (bx - hsize[0] // 2, by + br + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (190, 190, 190), 1, cv2.LINE_AA)

    def draw_hud(self, frame, w):
        cv2.rectangle(frame, (0, 0), (w, HUD_HEIGHT), (25, 20, 20), -1)
        cv2.putText(frame, f"SCORE {self.score}", (20, 38),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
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
    def center_text(frame, text, scale, dy=0):
        h, w = frame.shape[:2]
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 3)[0]
        org = ((w - size[0]) // 2, (h + size[1]) // 2 + dy)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_DUPLEX,
                    scale, (255, 255, 255), 3, cv2.LINE_AA)


# --- Hand tracking ------------------------------------------------------------
MODEL_FILE = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def ensure_model():
    import os
    import urllib.request

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
    if not os.path.exists(path):
        print(f"Downloading hand landmark model (~7.5 MB) from\n  {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, path)
        print("Done.")
    return path


class HandTracker:
    """Wraps MediaPipe HandLandmarker; returns smoothed index-fingertip cursors.

    Cursors are (x, y, prev_x, prev_y, label) — the previous position enables
    swept hit detection so fast swipes can't tunnel through circles.
    Smoothing is adaptive: strong when the hand is still (kills jitter),
    nearly zero when it moves fast (kills lag). A hand that drops out of
    detection keeps its cursor alive for GRACE seconds so momentary losses
    (motion blur, edge of frame) don't interrupt play.
    """

    GRACE = 0.35  # seconds a lost hand's cursor survives

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.4,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.tracks = []  # [{x, y, px, py, label, seen}]
        self.last_ts = 0

    def cursors(self, frame_bgr):
        """Returns list of (x, y, prev_x, prev_y, label) in frame pixel coords."""
        h, w = frame_bgr.shape[:2]
        scale = DETECT_WIDTH / w
        small = cv2.resize(frame_bgr, (DETECT_WIDTH, int(h * scale)))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(self.last_ts + 1, int(time.perf_counter() * 1000))
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)

        raw = []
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

    sounds = build_sounds()
    game = Game(sounds)
    tracker = HandTracker()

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

            cursors = tracker.cursors(frame)
            game.update(now, cursors, w, h)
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
    cli = parser.parse_args()
    main(start_fullscreen=not cli.windowed, camera_index=cli.camera)
