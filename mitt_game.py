"""Timed 2-D mitt game with difficulty presets and combo speed-up."""
import math
import random
import time
import cv2


DIFFICULTY_CONFIG = {
    "NORMAL": {"ttl": 2.2, "radius_ratio": 0.110, "points": 10},
    "HARD": {"ttl": 1.45, "radius_ratio": 0.095, "points": 15},
    "INSANE": {"ttl": 1.00, "radius_ratio": 0.085, "points": 20},
}
DIFFICULTY_ORDER = ["NORMAL", "HARD", "INSANE"]


class MittGame:
    def __init__(self, difficulty="NORMAL"):
        self.difficulty = difficulty if difficulty in DIFFICULTY_CONFIG else "NORMAL"
        self._reset_round_vars()

    def _reset_round_vars(self):
        self.enabled = False
        self.hits = self.misses = self.score = self.combo = self.max_combo = 0
        self.target_side = "left"
        self.target = None
        self.deadline = 0.0
        self.current_ttl = DIFFICULTY_CONFIG[self.difficulty]["ttl"]
        self.previous = {"left": None, "right": None}
        self.armed = {"left": True, "right": True}
        self.recent_peak_speed = {"left": (0.0, 0.0), "right": (0.0, 0.0)}
        self.message = ""
        self.message_until = 0.0
        self.hit_flash = None
        self.radius = 50
        self.last_update = None
        self.round_until = 0.0
        self.remaining = 60.0
        self.finished = False

    def set_difficulty(self, difficulty):
        if difficulty in DIFFICULTY_CONFIG:
            self.difficulty = difficulty
            self.current_ttl = DIFFICULTY_CONFIG[self.difficulty]["ttl"]

    def cycle_difficulty(self):
        idx = (DIFFICULTY_ORDER.index(self.difficulty) + 1) % len(DIFFICULTY_ORDER)
        self.set_difficulty(DIFFICULTY_ORDER[idx])
        return self.difficulty

    @property
    def attempts(self):
        return self.hits + self.misses

    @property
    def accuracy(self):
        return 100.0 * self.hits / self.attempts if self.attempts else 0.0

    def toggle(self):
        if self.enabled:
            self.enabled = False
            self.target = None
        else:
            saved_diff = self.difficulty
            self._reset_round_vars()
            self.difficulty = saved_diff
            self.enabled = True
            self.round_until = time.monotonic() + 60.0
        self.previous = dict.fromkeys(("left", "right"))

    def _spawn(self, shape, now, hands=None):
        h, w = shape[:2]
        cfg = DIFFICULTY_CONFIG[self.difficulty]
        self.radius = max(26, int(min(h, w) * cfg["radius_ratio"]))

        # 콤보 3회마다 표적 지속 시간이 0.10초씩 추가로 빨라짐 (최소 0.75초)
        combo_reduction = (self.combo // 3) * 0.10
        self.current_ttl = max(0.75, cfg["ttl"] - combo_reduction)

        lo, hi = (0.20, 0.44) if self.target_side == "left" else (0.56, 0.80)
        self.target = (
            int(w * random.uniform(lo, hi)),
            int(h * random.uniform(0.26, 0.52)),
        )
        self.deadline = min(now + self.current_ttl, self.round_until)
        self.previous = dict.fromkeys(("left", "right"))
        self.recent_peak_speed = {"left": (0.0, 0.0), "right": (0.0, 0.0)}

        for s in ("left", "right"):
            hp = (hands or {}).get(s)
            if hp is not None and math.dist(hp, self.target) <= self.radius * 1.25:
                self.armed[s] = False
            else:
                self.armed[s] = True

    def update(self, shape, hands, angles=None, shoulder_width=0, timestamp=None):
        now = time.monotonic() if timestamp is None else timestamp
        if not self.enabled:
            return
        self.remaining = max(0.0, self.round_until - now)
        if now >= self.round_until:
            if self.target is not None:
                self.misses += 1
            self.enabled = False
            self.finished = True
            self.target = None
            return
        if self.target is None:
            self._spawn(shape, now, hands)
        if now >= self.deadline:
            self.misses += 1
            self.combo = 0
            self.message, self.message_until = "시간 초과", now + 0.55
            self.target_side = "right" if self.target_side == "left" else "left"
            self._spawn(shape, now, hands)
            return

        side = self.target_side
        p = (hands or {}).get(side)
        angle = (angles or {}).get(side)
        if p is None or angle is None:
            self.previous[side] = None
            return

        p = tuple(map(float, p))
        norm_base = max(float(shoulder_width), 40.0)
        dist_to_target = math.dist(p, self.target)

        if angle <= 135 or dist_to_target > self.radius * 1.30:
            self.armed[side] = True

        prev = self.previous[side]
        speed = 0.0
        approach_speed = 0.0
        if prev is not None:
            old, t = prev
            dt = now - t
            if 0 < dt <= 0.30:
                speed = math.dist(old, p) / dt / norm_base
                prev_dist = math.dist(old, self.target)
                approach_speed = (prev_dist - dist_to_target) / dt / norm_base
                if speed >= 0.25:
                    self.recent_peak_speed[side] = (speed, now)

        peak_s, peak_t = self.recent_peak_speed[side]
        has_punch_momentum = (speed >= 0.22) or (
            (now - peak_t <= 0.20) and (peak_s >= 0.38)
        )

        is_hit_pose = (angle >= 122 and has_punch_momentum) or (
            angle >= 105 and approach_speed >= 0.30
        )

        if (
            self.armed[side]
            and dist_to_target <= self.radius * 1.25
            and is_hit_pose
        ):
            pts = DIFFICULTY_CONFIG[self.difficulty]["points"]
            self.hits += 1
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            self.score += pts
            self.message, self.message_until = f"명중! +{pts}", now + 0.55
            color = (245, 165, 55) if side == "left" else (55, 65, 245)
            self.hit_flash = (
                self.target[0],
                self.target[1],
                self.radius,
                color,
                now + 0.14,
            )
            self.target_side = "right" if side == "left" else "left"
            self._spawn(shape, now, hands)
            return side

        self.previous[side] = (p, now)

    def draw(self, frame):
        now = time.monotonic()
        h, w = frame.shape[:2]

        # 게임 모드 활성 시 우측 상단에 현재 난이도와 표적 제한 시간 표시
        if self.enabled:
            badge = f"{self.difficulty} | TTL {self.current_ttl:.2f}s"
            (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            bx1 = w - bw - 24
            cv2.rectangle(frame, (bx1, 12), (w - 12, 22 + bh + 6), (15, 18, 24), -1)
            badge_col = (
                (213, 255, 69)
                if self.difficulty == "NORMAL"
                else (0, 180, 255)
                if self.difficulty == "HARD"
                else (82, 91, 255)
            )
            cv2.putText(
                frame,
                badge,
                (bx1 + 6, 18 + bh),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                badge_col,
                2,
                cv2.LINE_AA,
            )

        if self.hit_flash is not None:
            fx, fy, fr, fcol, f_until = self.hit_flash
            if now < f_until:
                cv2.circle(
                    frame, (fx, fy), int(fr * 1.25), (213, 255, 69), 4, cv2.LINE_AA
                )
            else:
                self.hit_flash = None

        if not self.enabled or self.target is None:
            return
        color = (245, 165, 55) if self.target_side == "left" else (55, 65, 245)
        label = "L" if self.target_side == "left" else "R"
        x, y = self.target
        r = self.radius
        cv2.circle(frame, (x, y), r, (15, 15, 20), 7, cv2.LINE_AA)
        cv2.circle(frame, (x, y), r, color, 3, cv2.LINE_AA)
        cv2.circle(frame, (x, y), max(8, r // 2), color, 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            label,
            (x - 10, y + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        ttl = max(0.1, self.current_ttl)
        frac = max(0.0, min(1.0, (self.deadline - now) / ttl))
        cv2.ellipse(
            frame, (x, y), (r + 7, r + 7), -90, 0, 360 * frac, color, 3, cv2.LINE_AA
        )
