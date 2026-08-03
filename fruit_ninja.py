"""
FRUIT NINJA - Hand Tracking Edition (Pro)
==========================================
Slice fruits with your hand using your webcam!

Built with OpenCV + MediaPipe (Tasks API) + NumPy.

Rules (endless mode - game over when your score drops to ZERO!):
    - You start with 25 points  (your "life bar")
    - Slice a fruit          -> +1 point (+1 extra for red apples)
    - Slice 3+ fruits fast   -> COMBO bonus
    - Slice a bomb           -> EXPLOSION, -10 points
    - Miss a fruit           -> -1 point
    - Score hits ZERO        -> GAME OVER (restart to try again)
    - Missing bombs is fine!

Controls:
    - SPACE  start / restart
    - P      pause / resume
    - R      back to menu
    - Q/ESC or the window X button -> quit
"""

import os
import sys
import time
import math
import random
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
CAM_INDEX = 0
PROC_W, PROC_H = 640, 480          # inference resolution (speeds up tracking)
GRAVITY = 0.38
SPAWN_INTERVAL_START = 0.9         # seconds between spawns at start
SPAWN_INTERVAL_MIN = 0.38          # fastest spawn rate
BOMB_CHANCE_START = 0.12
BOMB_CHANCE_MAX = 0.26
TRAIL_LENGTH = 14                  # blade trail points
SLICE_MIN_SPEED = 2.0              # min fingertip speed -> slice
BOMB_PENALTY = 10
MISS_PENALTY = 1
APPLE_BONUS = 2                    # total points for a red apple
START_SCORE = 25                   # starting points - hit 0 and it's game over
FPS_UPDATE_EVERY = 10

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "models", "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
HIGHSCORE_FILE = os.path.join(_HERE, "highscore.txt")
WINDOW_NAME = "Fruit Ninja - Hand Tracking"

# Fruit palette: (name, BGR color, radius)
FRUITS = [
    ("watermelon", (60, 170, 60),  52),
    ("orange",     (0, 140, 255),  40),
    ("apple",      (40, 40, 220),  38),
    ("lemon",      (0, 230, 255),  34),
    ("plum",       (180, 60, 180), 36),
    ("berry",      (220, 120, 40), 30),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print("Downloading hand landmarker model (~8 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def seg_circle_hit(p1, p2, center, radius):
    """True if segment p1->p2 passes within `radius` of `center`."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    d = p2 - p1
    L2 = d @ d
    if L2 < 1e-9:
        return np.linalg.norm(c - p1) <= radius
    t = clamp(((c - p1) @ d) / L2, 0.0, 1.0)
    closest = p1 + t * d
    return np.linalg.norm(c - closest) <= radius


def make_gradient(w, h, top=(140, 90, 40), bottom=(90, 40, 10)):
    """Vertical gradient background (BGR)."""
    top = np.array(top, dtype=np.float32)
    bottom = np.array(bottom, dtype=np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    grad = top[None, None, :] * (1 - t) + bottom[None, None, :] * t
    return np.repeat(grad, w, axis=1).astype(np.uint8)


# ----------------------------------------------------------------------------
# Entities
# ----------------------------------------------------------------------------

class Fruit:
    def __init__(self, w, h, difficulty=0.0):
        chance = BOMB_CHANCE_START + (BOMB_CHANCE_MAX - BOMB_CHANCE_START) * difficulty
        self.is_bomb = random.random() < chance
        name, color, radius = random.choice(FRUITS)
        self.name = name
        self.color = color
        self.radius = 34 if self.is_bomb else radius

        self.x = random.uniform(self.radius + 40, w - self.radius - 40)
        self.y = h + self.radius + 10
        apex = random.uniform(h * 0.12, h * 0.32)
        self.vy = -math.sqrt(2 * GRAVITY * (self.y - apex))
        target_x = w / 2 + random.uniform(-w * 0.28, w * 0.28)
        flight_frames = 2 * (-self.vy) / GRAVITY
        self.vx = (target_x - self.x) / flight_frames
        self.angle = random.uniform(0, 360)
        self.spin = random.uniform(-6, 6)
        self.sliced = False

    def update(self):
        self.vy += GRAVITY
        self.x += self.vx
        self.y += self.vy
        self.angle += self.spin

    def off_screen(self, h):
        return self.vy > 0 and self.y - self.radius > h + 20

    def draw(self, frame):
        c = (int(self.x), int(self.y))
        if self.is_bomb:
            cv2.circle(frame, c, self.radius, (30, 30, 30), -1)
            cv2.circle(frame, c, self.radius, (200, 200, 200), 2)
            hl = (int(self.x - self.radius * 0.35), int(self.y - self.radius * 0.35))
            cv2.circle(frame, hl, int(self.radius * 0.22), (120, 120, 120), -1)
            fx = int(self.x + self.radius * 0.5 * math.cos(math.radians(self.angle - 90)))
            fy = int(self.y + self.radius * 0.5 * math.sin(math.radians(self.angle - 90)))
            cv2.line(frame, c, (fx, fy), (80, 80, 80), 3)
            cv2.circle(frame, (fx, fy), 4, (0, 200, 255), -1)
            cv2.circle(frame, (fx, fy), 8, (0, 140, 255), 2)
        else:
            cv2.circle(frame, c, self.radius, self.color, -1)
            if self.name == "watermelon":
                cv2.circle(frame, c, self.radius, (30, 110, 30), 4)
            hl = (int(self.x - self.radius * 0.35), int(self.y - self.radius * 0.35))
            cv2.circle(frame, hl, int(self.radius * 0.2), (255, 255, 255), -1)
            sx = int(self.x + 10 * math.cos(math.radians(self.angle - 90)))
            sy = int(self.y + 10 * math.sin(math.radians(self.angle - 90)))
            cv2.line(frame, c, (sx, sy), (60, 100, 40), 4)

    def halves(self):
        return [FruitHalf(self, -1), FruitHalf(self, +1)]


class FruitHalf:
    def __init__(self, fruit, side):
        self.color = fruit.color
        self.is_bomb_piece = fruit.is_bomb
        self.radius = fruit.radius
        self.x, self.y = fruit.x, fruit.y
        self.vx = fruit.vx + side * random.uniform(2.5, 4.5)
        self.vy = fruit.vy - random.uniform(1.0, 3.0)
        self.side = side
        self.angle = fruit.angle
        self.spin = side * random.uniform(4, 10)
        self.life = 1.0

    def update(self):
        self.vy += GRAVITY
        self.x += self.vx
        self.y += self.vy
        self.angle += self.spin
        self.life -= 0.008

    def dead(self, h):
        return self.y - self.radius > h + 40 or self.life <= 0

    def draw(self, frame):
        c = (int(self.x), int(self.y))
        r = self.radius
        overlay = frame.copy()
        start = 0 if self.side < 0 else 180
        if self.is_bomb_piece:
            cv2.ellipse(overlay, c, (r, r), self.angle, start, start + 180,
                        (40, 40, 40), -1)
        else:
            cv2.ellipse(overlay, c, (r, r), self.angle, start, start + 180,
                        self.color, -1)
            inner = tuple(int(ch + (255 - ch) * 0.55) for ch in self.color)
            cv2.ellipse(overlay, c, (int(r * 0.82), int(r * 0.82)), self.angle,
                        start, start + 180, inner, -1)
            cv2.ellipse(overlay, c, (int(r * 0.82), int(r * 0.82)), self.angle,
                        start, start + 180, self.color, 2)
        alpha = clamp(self.life, 0, 1) * 0.95
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


class Splash:
    """Juice splat particles."""
    def __init__(self, x, y, color, n=26):
        self.parts = []
        for _ in range(n):
            ang = random.uniform(0, 2 * math.pi)
            spd = random.uniform(2, 9)
            self.parts.append({
                "x": x, "y": y,
                "vx": math.cos(ang) * spd,
                "vy": math.sin(ang) * spd - 3,
                "r": random.randint(3, 8),
                "life": 1.0,
            })
        self.color = color

    def update(self):
        for p in self.parts:
            p["vy"] += GRAVITY * 0.6
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["life"] -= 0.035

    def dead(self):
        return all(p["life"] <= 0 for p in self.parts)

    def draw(self, frame):
        overlay = frame.copy()
        for p in self.parts:
            if p["life"] > 0:
                cv2.circle(overlay, (int(p["x"]), int(p["y"])), p["r"],
                           self.color, -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)


class Explosion:
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.life = 1.0
        self.parts = []
        for _ in range(70):
            ang = random.uniform(0, 2 * math.pi)
            spd = random.uniform(3, 15)
            col = random.choice([(0, 80, 255), (0, 160, 255), (0, 220, 255),
                                 (200, 200, 200), (80, 80, 80)])
            self.parts.append({"x": x, "y": y,
                               "vx": math.cos(ang) * spd,
                               "vy": math.sin(ang) * spd,
                               "r": random.randint(2, 7),
                               "color": col,
                               "life": 1.0})

    def update(self):
        self.life -= 0.03
        for p in self.parts:
            p["vy"] += GRAVITY * 0.4
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["life"] -= 0.04

    def dead(self):
        return self.life <= 0

    def draw(self, frame):
        overlay = frame.copy()
        rad = int((1.0 - self.life) * 180)
        if rad > 1 and self.life > 0.3:
            cv2.circle(overlay, (int(self.x), int(self.y)), rad, (0, 100, 255), 5)
        for p in self.parts:
            if p["life"] > 0:
                cv2.circle(overlay, (int(p["x"]), int(p["y"])), p["r"],
                           p["color"], -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)


class FloatingText:
    def __init__(self, x, y, text, color=(255, 255, 255), scale=1.0):
        self.x, self.y = x, y
        self.text = text
        self.color = color
        self.scale = scale
        self.life = 1.0

    def update(self):
        self.y -= 1.6
        self.life -= 0.02

    def dead(self):
        return self.life <= 0

    def draw(self, frame):
        alpha = clamp(self.life, 0, 1)
        col = tuple(int(c * alpha) for c in self.color)
        cv2.putText(frame, self.text, (int(self.x), int(self.y)),
                    cv2.FONT_HERSHEY_DUPLEX, self.scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(frame, self.text, (int(self.x), int(self.y)),
                    cv2.FONT_HERSHEY_DUPLEX, self.scale, col, 2, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Hand tracking
# ----------------------------------------------------------------------------

class HandTracker:
    def __init__(self, out_w, out_h):
        ensure_model()
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = 0
        # scale factors from inference resolution to display resolution
        self.sx = out_w / PROC_W
        self.sy = out_h / PROC_H

    def process(self, small_bgr):
        """Input: small BGR frame. Return 21 (x, y) display-pixel landmarks or None."""
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self.landmarker.detect_for_video(mp_image, ts)
        if not result.hand_landmarks:
            return None
        lm = result.hand_landmarks[0]
        return [(int(p.x * PROC_W * self.sx), int(p.y * PROC_H * self.sy))
                for p in lm]

    def close(self):
        self.landmarker.close()


def draw_hand(frame, landmarks):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, landmarks[a], landmarks[b], (0, 220, 120), 2)
    for i, pt in enumerate(landmarks):
        r = 5 if i in (4, 8, 12, 16, 20) else 3
        cv2.circle(frame, pt, r, (255, 180, 0), -1)


# ----------------------------------------------------------------------------
# Game
# ----------------------------------------------------------------------------

class Game:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.best = self.load_best()
        self.reset()

    @staticmethod
    def load_best():
        try:
            with open(HIGHSCORE_FILE, "r") as f:
                return int(f.read().strip())
        except Exception:
            return 0

    def save_best(self):
        try:
            with open(HIGHSCORE_FILE, "w") as f:
                f.write(str(self.best))
        except Exception:
            pass

    def reset(self):
        self.score = START_SCORE
        self.fruits = []
        self.halves = []
        self.splashes = []
        self.explosions = []
        self.texts = []
        self.trail = []
        self.state = "start"          # start | playing | paused | gameover
        self.over_time = 0.0          # when the game ended (for restart delay)
        self.start_time = time.time()
        self.last_spawn = 0
        self.combo_window = []
        self.shake = 0
        self.sliced_total = 0
        self.new_best_shown = False

    # -- spawning -----------------------------------------------------------
    def difficulty(self):
        return clamp((time.time() - self.start_time) / 90.0, 0, 1)

    def maybe_spawn(self):
        now = time.time()
        d = self.difficulty()
        interval = SPAWN_INTERVAL_START - (SPAWN_INTERVAL_START - SPAWN_INTERVAL_MIN) * d
        if now - self.last_spawn >= interval:
            self.last_spawn = now
            count = 1 if random.random() > 0.25 + 0.25 * d else 2
            for _ in range(count):
                self.fruits.append(Fruit(self.w, self.h, d))

    # -- slicing ------------------------------------------------------------
    def slice_check(self, p1, p2):
        speed = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if speed < SLICE_MIN_SPEED:
            return
        cut_now = []
        for fruit in list(self.fruits):
            if fruit.sliced:
                continue
            if seg_circle_hit(p1, p2, (fruit.x, fruit.y), fruit.radius):
                fruit.sliced = True
                cut_now.append(fruit)

        for fruit in cut_now:
            self.fruits.remove(fruit)
            if fruit.is_bomb:
                self.hit_bomb(fruit)
            else:
                self.cut_fruit(fruit)

        # combo: several fruits within a short window
        now = time.time()
        n_fruit = sum(1 for f in cut_now if not f.is_bomb)
        if n_fruit:
            self.combo_window.append((now, n_fruit))
            self.combo_window = [(t, n) for t, n in self.combo_window
                                 if now - t < 0.6]
            total = sum(n for _, n in self.combo_window)
            if total >= 3:
                self.score += total
                self.texts.append(FloatingText(
                    p2[0] - 60, p2[1] - 40,
                    f"COMBO x{total}! +{total}", (0, 255, 255), 1.2))
                self.combo_window.clear()

    def cut_fruit(self, fruit):
        pts = APPLE_BONUS if fruit.name == "apple" else 1
        self.score += pts
        self.sliced_total += 1
        self.halves.extend(fruit.halves())
        self.splashes.append(Splash(fruit.x, fruit.y, fruit.color))
        if fruit.name == "apple":
            self.texts.append(FloatingText(
                fruit.x, fruit.y - 50, f"CRITICAL +{pts}", (80, 80, 255), 1.0))

    def game_over_check(self):
        """Lose the game when your points are drained to zero."""
        if self.score <= 0:
            self.score = 0
            self.state = "gameover"
            self.over_time = time.time()
            self.best = max(self.best, self.score)
            return True
        return False

    def hit_bomb(self, fruit):
        self.score = max(0, self.score - BOMB_PENALTY)
        self.explosions.append(Explosion(fruit.x, fruit.y))
        self.texts.append(FloatingText(
            fruit.x - 90, fruit.y, f"BOMB! -{BOMB_PENALTY}", (0, 0, 255), 1.3))
        self.shake = 20
        self.game_over_check()

    def miss_fruit(self, fruit):
        if fruit.is_bomb:
            return                              # missed bombs are forgiven
        self.score = max(0, self.score - MISS_PENALTY)
        self.texts.append(FloatingText(
            self.w // 2 - 60, self.h // 2 - 80,
            f"MISS! -{MISS_PENALTY}", (0, 0, 255), 1.2))
        self.game_over_check()

    # -- main update ---------------------------------------------------------
    def update(self, fingertip):
        if self.state != "playing":
            return

        self.maybe_spawn()

        if fingertip is not None:
            self.trail.append(fingertip)
            if len(self.trail) > TRAIL_LENGTH:
                self.trail.pop(0)
            if len(self.trail) >= 2:
                self.slice_check(self.trail[-2], self.trail[-1])
        else:
            if self.trail:
                self.trail = self.trail[-4:]

        for fruit in list(self.fruits):
            fruit.update()
            if fruit.off_screen(self.h):
                self.fruits.remove(fruit)
                self.miss_fruit(fruit)

        for lst in (self.halves, self.splashes, self.explosions, self.texts):
            for item in list(lst):
                item.update()
                if isinstance(item, FruitHalf):
                    if item.dead(self.h):
                        lst.remove(item)
                elif item.dead():
                    lst.remove(item)

        # new-best celebration
        self.best = max(self.best, self.score)
        if not self.new_best_shown and self.best > START_SCORE and self.score >= self.best:
            self.new_best_shown = True
            self.texts.append(FloatingText(
                self.w // 2 - 160, self.h // 2 - 120,
                "NEW BEST SCORE!", (0, 255, 255), 1.4))

        self.shake = max(0, self.shake - 1)

    # -- drawing -------------------------------------------------------------
    def draw_blade(self, frame):
        n = len(self.trail)
        for i in range(1, n):
            alpha = i / n
            thickness = max(2, int(alpha * 12))
            # neon glow: outer cyan layer + white core
            cv2.line(frame, self.trail[i - 1], self.trail[i],
                     (255, 255, 120), thickness + 6)
            cv2.line(frame, self.trail[i - 1], self.trail[i],
                     (int(255 * alpha), 255, 255), thickness)
        if n:
            tip = self.trail[-1]
            cv2.circle(frame, tip, 10, (255, 255, 255), -1)
            cv2.circle(frame, tip, 15, (255, 255, 120), 2)

    def draw_score_dial(self, frame):
        """Circle gauge showing points - game over when it empties to zero."""
        cx, cy, r = self.w - 120, 120, 62
        track_width = 14
        # dial background
        cv2.circle(frame, (cx, cy), r + track_width // 2 + 6, (0, 0, 0), -1)
        cv2.circle(frame, (cx, cy), r, (60, 60, 60), track_width)
        frac = clamp(self.score / START_SCORE, 0.0, 1.0)
        end_angle = -90 + 360 * frac
        green = int(clamp(255 * frac * 1.4, 40, 255))
        red = int(clamp(255 * (1 - frac) + 30, 30, 255))
        col = (0, green, red)
        cv2.ellipse(frame, (cx, cy), (r, r), 0, -90, end_angle, col, track_width)
        cv2.putText(frame, str(self.score), (cx - 28 if self.score < 100 else cx - 48,
                    cy + 14), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(frame, "POINTS", (cx - 42, cy + r + 45),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

    def draw_hud(self, frame):
        # score panel
        cv2.rectangle(frame, (10, 10), (230, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (230, 100), (255, 255, 255), 2)
        cv2.putText(frame, f"SCORE  {self.score}", (25, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"BEST   {max(self.best, self.score)}", (25, 84),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

    def draw_start(self, frame):
        overlay = np.zeros_like(frame)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cx = self.w // 2
        cy = self.h // 2

        # decorative fruit row
        for i, (name, color, r) in enumerate(FRUITS):
            cv2.circle(frame, (cx - 260 + i * 105, cy - 220), 26, color, -1)
            cv2.circle(frame, (cx - 268 + i * 105, cy - 228), 7,
                       (255, 255, 255), -1)

        cv2.putText(frame, "FRUIT NINJA", (cx - 355, cy - 120),
                    cv2.FONT_HERSHEY_DUPLEX, 2.8, (0, 255, 120), 6, cv2.LINE_AA)
        cv2.putText(frame, "Hand Tracking Edition", (cx - 240, cy - 65),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

        lines = [
            ("Slice fruits with your index finger!", (230, 230, 230)),
            (f"You start with {START_SCORE} POINTS.", (0, 255, 120)),
            (f"Bomb  =  -{BOMB_PENALTY} pts   Miss  =  -{MISS_PENALTY} pt",
             (90, 90, 255)),
            (f"Red apple  =  +{APPLE_BONUS} pts", (80, 80, 255)),
            ("Slice 3+ fast  =  COMBO bonus", (0, 255, 255)),
            ("", (0, 0, 0)),
            ("POINTS REACH 0  =>  GAME OVER!", (80, 80, 255)),
            ("", (0, 0, 0)),
            ("SPACE  start      P  pause      Q / X  quit", (255, 255, 255)),
        ]
        y = cy - 5
        for ln, col in lines:
            cv2.putText(frame, ln, (cx - 320, y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, col, 2, cv2.LINE_AA)
            y += 42
        if self.best > 0:
            cv2.putText(frame, f"BEST: {self.best}", (cx - 90, y + 15),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

    def draw_paused(self, frame):
        overlay = np.zeros_like(frame)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cx = self.w // 2
        cy = self.h // 2
        cv2.putText(frame, "PAUSED", (cx - 180, cy),
                    cv2.FONT_HERSHEY_DUPLEX, 2.4, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(frame, "Press P to resume", (cx - 180, cy + 60),
                    cv2.FONT_HERSHEY_DUPLEX, 0.95, (220, 220, 220), 2, cv2.LINE_AA)

    def draw_gameover(self, frame):
        overlay = np.zeros_like(frame)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cx = self.w // 2
        cy = self.h // 2
        cv2.putText(frame, "GAME OVER", (cx - 330, cy - 90),
                    cv2.FONT_HERSHEY_DUPLEX, 2.8, (0, 0, 255), 6, cv2.LINE_AA)
        cv2.putText(frame, "Your points ran out!", (cx - 260, cy - 25),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, (230, 230, 230), 2, cv2.LINE_AA)
        cv2.putText(frame, f"FRUITS SLICED: {self.sliced_total}",
                    (cx - 230, cy + 45),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"BEST SCORE  : {self.best}",
                    (cx - 230, cy + 90),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Press SPACE to play again - Q / X to quit",
                    (cx - 420, cy + 160),
                    cv2.FONT_HERSHEY_DUPLEX, 0.95, (220, 220, 220), 2, cv2.LINE_AA)

    def render(self, frame, landmarks):
        work = frame

        if self.shake > 0:
            dx = random.randint(-self.shake, self.shake)
            dy = random.randint(-self.shake, self.shake)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            work = cv2.warpAffine(work, M, (self.w, self.h))

        for s in self.splashes:
            s.draw(work)
        for f in self.fruits:
            f.draw(work)
        for hf in self.halves:
            hf.draw(work)
        for e in self.explosions:
            e.draw(work)
        for t in self.texts:
            t.draw(work)

        if landmarks:
            draw_hand(work, landmarks)
        self.draw_blade(work)
        self.draw_hud(work)
        if self.state == "playing":
            self.draw_score_dial(work)

        if self.state == "start":
            self.draw_start(work)
        elif self.state == "paused":
            self.draw_paused(work)
        elif self.state == "gameover":
            self.draw_gameover(work)

        return work


# ----------------------------------------------------------------------------
# Self-test (headless, no webcam/window needed)
# ----------------------------------------------------------------------------

def self_test():
    g = Game(1080, 720)
    g.state = "playing"

    # 1. Physics: fruit rises, then falls off screen
    f = Fruit(1080, 720)
    f.is_bomb = False
    f.name, f.color = "orange", (0, 140, 255)
    y0 = f.y
    for _ in range(15):
        f.update()
    assert f.y < y0, "fruit should move up first"
    guard = 0
    while not f.off_screen(720) and guard < 5000:
        f.update()
        guard += 1
    assert f.off_screen(720)
    print("[PASS] fruit physics: rises then falls off screen")

    # 2. Slice a fruit -> +1, halves + splash
    g.fruits = [Fruit(1080, 720)]
    target = g.fruits[0]
    target.is_bomb, target.name = False, "orange"
    before = g.score
    g.slice_check((target.x - 80, target.y), (target.x + 80, target.y))
    assert g.score == before + 1 and not g.fruits and len(g.halves) == 2 \
        and len(g.splashes) == 1
    print("[PASS] fruit slice: +1 score, halves and splash created")

    # 3. Red apple -> +APPLE_BONUS (critical)
    g.reset(); g.state = "playing"
    a = Fruit(1080, 720)
    a.is_bomb, a.name = False, "apple"
    g.fruits = [a]
    g.slice_check((a.x - 80, a.y), (a.x + 80, a.y))
    assert g.score == START_SCORE + APPLE_BONUS, \
        f"expected +{APPLE_BONUS}, got {g.score}"
    print(f"[PASS] critical (red apple) gives +{APPLE_BONUS}")

    # 4. Bomb -> -BOMB_PENALTY, explosion, game continues if points remain
    g.reset(); g.state = "playing"
    b = Fruit(1080, 720)
    b.is_bomb = True
    g.fruits = [b]
    g.slice_check((b.x - 80, b.y), (b.x + 80, b.y))
    assert g.score == START_SCORE - BOMB_PENALTY and len(g.explosions) == 1
    assert g.state == "playing", "bomb should not end game while points remain"
    print(f"[PASS] bomb slice: -{BOMB_PENALTY} pts, explosion, game continues")

    # 5. Bomb drains points to zero -> GAME OVER
    g.reset(); g.state = "playing"; g.score = 5
    b2 = Fruit(1080, 720); b2.is_bomb = True
    g.fruits = [b2]
    g.slice_check((b2.x - 80, b2.y), (b2.x + 80, b2.y))
    assert g.score == 0 and g.state == "gameover", \
        f"expected gameover at 0, state={g.state}, score={g.score}"
    print("[PASS] points reach 0 => GAME OVER")

    # 6. Miss -> -1 pt; missed bombs forgiven; miss at 1 pt => game over
    g.reset(); g.state = "playing"
    nf = Fruit(1080, 720); nf.is_bomb, nf.name = False, "lemon"
    g.miss_fruit(nf)
    assert g.score == START_SCORE - 1 and g.state == "playing"
    bm = Fruit(1080, 720); bm.is_bomb = True
    g.miss_fruit(bm)
    assert g.score == START_SCORE - 1 and g.state == "playing"
    g.score = 1
    nf2 = Fruit(1080, 720); nf2.is_bomb, nf2.name = False, "lemon"
    g.miss_fruit(nf2)
    assert g.score == 0 and g.state == "gameover"
    print("[PASS] miss: -1 pt (bombs forgiven); missed fruit at 1 pt => GAME OVER")

    # 7. Full loop survives repeated bombs ending the game
    g.reset(); g.state = "playing"
    for _ in range(10):
        bb = Fruit(1080, 720); bb.is_bomb = True
        g.fruits.append(bb)
        g.slice_check((bb.x - 80, bb.y), (bb.x + 80, bb.y))
    assert g.state == "gameover" and g.score == 0
    print("[PASS] repeated bombs drain to 0 => GAME OVER")

    # 8. Collision maths
    assert seg_circle_hit((0, 0), (100, 0), (50, 10), 15)
    assert not seg_circle_hit((0, 0), (100, 0), (50, 40), 15)
    print("[PASS] segment-circle collision detection")

    # 9. Full update/render loop incl. gameover render
    g.reset()
    frame = np.zeros((720, 1080, 3), dtype=np.uint8)
    g.state = "playing"
    for i in range(180):
        g.update((400 + i, 300))
        frame = g.render(frame, None)
    g.state = "gameover"
    frame = g.render(frame, None)
    assert frame.shape == (720, 1080, 3)
    print("[PASS] full update/render loop (playing + gameover)")

    # 10. High score save/load round-trip
    g.best = 123
    g.save_best()
    assert Game.load_best() == 123
    os.remove(HIGHSCORE_FILE)
    assert Game.load_best() == 0
    print("[PASS] high-score persistence")

    # 11. Best tracks live high score while playing (combo may add bonus)
    g.best = 0                      # clear leftover best from test 10
    g.reset(); g.state = "playing"
    for _ in range(5):
        fr = Fruit(1080, 720); fr.is_bomb, fr.name = False, "lemon"
        g.fruits = [fr]
        g.slice_check((fr.x - 80, fr.y), (fr.x + 80, fr.y))
        g.update(None)
        g.halves.clear(); g.splashes.clear(); g.texts.clear()
    assert g.score >= START_SCORE + 5 and g.best == g.score
    print("[PASS] best score tracks run while alive (combo bonus applied)")

    print("\nALL SELF-TESTS PASSED OK")


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------

def main():
    if "--self-test" in sys.argv:
        self_test()
        return

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        sys.exit(1)

    # Fullscreen window covering the whole screen
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)

    # Display/game resolution = actual screen resolution
    visible = cv2.getWindowImageRect(WINDOW_NAME)
    scr_w = visible[2] if visible[2] > 100 else 1920
    scr_h = visible[3] if visible[3] > 100 else 1080

    tracker = HandTracker(scr_w, scr_h)
    game = Game(scr_w, scr_h)
    gradient_bg = make_gradient(scr_w, scr_h)

    prev_time = time.time()
    fps = 0.0
    frame_i = 0

    print("Fruit Ninja (hand tracking) started - FULLSCREEN.")
    print("SPACE = start | P = pause | R = menu | Q/ESC/X = quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("ERROR: Failed to read frame from webcam.")
            break
        frame = cv2.flip(frame, 1)

        # fast hand tracking on a small frame
        small = cv2.resize(frame, (PROC_W, PROC_H))
        landmarks = tracker.process(small)
        fingertip = landmarks[8] if landmarks else None

        # upscale camera feed to screen, blended over gradient background
        frame = cv2.resize(frame, (scr_w, scr_h))
        frame = cv2.addWeighted(frame, 0.88, gradient_bg, 0.12, 0)

        game.update(fingertip)
        out = game.render(frame, landmarks)

        # FPS counter (updated every few frames)
        frame_i += 1
        if frame_i % FPS_UPDATE_EVERY == 0:
            now = time.time()
            dt = (now - prev_time) / FPS_UPDATE_EVERY
            prev_time = now
            if dt > 0:
                fps = 0.8 * fps + 0.2 * (1.0 / dt)
        cv2.putText(out, f"FPS {fps:4.1f}", (20, scr_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, out)
        key = cv2.waitKey(1) & 0xFF

        # quit via window X button
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            if game.state in ("start", "gameover"):
                # small delay after game over so the SPACE press settles
                if game.state == "gameover" and \
                        time.time() - game.over_time < 0.7:
                    continue
                best = game.best
                game.reset()
                game.best = best
                game.state = "playing"
                game.start_time = time.time()
        elif key in (ord("p"), ord("P")):
            if game.state == "playing":
                game.state = "paused"
            elif game.state == "paused":
                game.state = "playing"
        elif key in (ord("r"), ord("R")):
            best = game.best
            game.reset()
            game.best = best

    game.save_best()
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
