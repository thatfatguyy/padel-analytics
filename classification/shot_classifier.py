"""
Gates (ALL must pass to register a shot):
  1. Cooldown: 1.0s minimum between shots
  2. Trajectory: 6+ real (non-Kalman) ball positions
  3. Ball speed: must be moving fast enough to be a real shot
  4. Velocity change: meaningful direction/speed change (30°+ or 50%+ speed diff)
  5. Player proximity: ball must be within 220px of a player
  6. Trajectory smoothness: no erratic teleporting
  7. Source quality: reject if most recent positions are all Kalman-predicted
"""

import numpy as np
from collections import deque
from dataclasses import dataclass
from enum import Enum
import yaml
import logging

logger = logging.getLogger(__name__)


class ShotType(Enum):
    FOREHAND = "forehand"
    BACKHAND = "backhand"
    SMASH    = "smash"
    LOB      = "lob"
    VOLLEY   = "volley"
    DRIVE    = "drive"
    UNKNOWN  = "unknown"


@dataclass
class ShotEvent:
    shot_type:       ShotType
    frame_number:    int
    timestamp:       float
    player_id:       str
    confidence:      float
    ball_position:   tuple
    player_position: tuple
    ball_velocity:   tuple
    notes:           str = ""


class ShotClassifier:

    def __init__(self, fps=25.0, frame_width=1920,
                 frame_height=1080, config_path="configs/config.yaml"):

        self.fps = fps
        self.fw  = frame_width
        self.fh  = frame_height

        cfg = {}
        try:
            with open(config_path) as f:
                cfg = yaml.safe_load(f).get("shot_classifier", {})
        except Exception:
            pass

        diag = np.sqrt(frame_width**2 + frame_height**2)
        self.vel_threshold   = cfg.get("velocity_change_threshold", 2.0) * (diag/2203)
        self.cooldown_frames = int(fps * cfg.get("cooldown_seconds", 1.0))
        self.min_traj        = cfg.get("min_trajectory_frames", 6)
        self.min_speed       = cfg.get("min_shot_speed_px", 12.0) * (diag/2203)
        self.max_player_dist = cfg.get("max_player_ball_dist_px", 220)
        self.debug           = cfg.get("debug", True)

        # (frame_num, x, y, source)
        self.ball_history: deque = deque(maxlen=30)
        self.frames_since_shot   = self.cooldown_frames + 1
        self.shots: list         = []

        self._c = dict(frames=0, ball=0, cooldown=0, short=0,
                       slow=0, no_vel=0, no_player=0,
                       not_smooth=0, bad_source=0, classified=0)

        logger.info(
            f"ShotClassifier | fps={fps} | "
            f"vel_thresh={self.vel_threshold:.1f}px | "
            f"min_speed={self.min_speed:.1f}px | "
            f"cooldown={self.cooldown_frames}f"
        )

    def update(self, ball_data, players,
               frame_number, pose_data=None) -> "ShotEvent | None":

        self._c["frames"] += 1
        self.frames_since_shot += 1

        if ball_data and ball_data.get("center"):
            cx, cy   = ball_data["center"]
            src      = ball_data.get("source", "motion")
            self.ball_history.append((frame_number, cx, cy, src))
            self._c["ball"] += 1

        # Gate 1: cooldown
        if self.frames_since_shot < self.cooldown_frames:
            self._c["cooldown"] += 1
            return None

        # Gate 2: need enough REAL positions (not Kalman)
        real = [p for p in self.ball_history if p[3] != "kalman"]
        if len(real) < self.min_traj:
            self._c["short"] += 1
            return None

        # Gate 3: source quality — last 4 detections must not all be Kalman
        last4 = list(self.ball_history)[-4:]
        if last4 and all(p[3] == "kalman" for p in last4):
            self._c["bad_source"] += 1
            return None

        # Gate 4: ball must be moving fast enough
        spd = self._current_speed(real)
        if spd < self.min_speed:
            self._c["slow"] += 1
            if self.debug and frame_number % 75 == 0:
                logger.debug(
                    f"[f{frame_number}] speed={spd:.1f} "
                    f"< min={self.min_speed:.1f}")
            return None

        # Gate 5: velocity change
        changed, velocity = self._check_velocity_change(real)
        if not changed:
            self._c["no_vel"] += 1
            return None

        # Gate 6: ball near a player
        _, bx, by, _ = self.ball_history[-1]
        ball_pos = (bx, by)
        player   = self._nearest_player(ball_pos, players)

        if player is None:
            self._c["no_player"] += 1
            return None

        dist = np.hypot(player["center"][0]-bx, player["center"][1]-by)
        if dist > self.max_player_dist:
            self._c["no_player"] += 1
            if self.debug:
                logger.debug(
                    f"[f{frame_number}] ball {dist:.0f}px from player "
                    f"(max={self.max_player_dist})")
            return None

        # Gate 7: trajectory smoothness
        if not self._is_smooth(real):
            self._c["not_smooth"] += 1
            return None

        # All gates passed
        shot_type, conf = self._classify(ball_pos, player, velocity, frame_number)
        if shot_type == ShotType.UNKNOWN:
            return None

        self.frames_since_shot = 0
        self._c["classified"] += 1

        event = ShotEvent(
            shot_type       = shot_type,
            frame_number    = frame_number,
            timestamp       = round(frame_number / self.fps, 2),
            player_id       = player.get("role", "Unknown"),
            confidence      = round(conf, 3),
            ball_position   = ball_pos,
            player_position = player["center"],
            ball_velocity   = (round(velocity[0],2), round(velocity[1],2)),
        )
        self.shots.append(event)

        logger.info(
            f"SHOT ▸ {shot_type.value:10s} | {conf:.0%} | "
            f"{event.player_id} | t={event.timestamp}s | "
            f"spd={spd:.0f}px | dist={dist:.0f}px"
        )
        return event

    def _current_speed(self, real_pts) -> float:
        if len(real_pts) < 2:
            return 0.0
        recent = real_pts[-4:]
        dists  = []
        for i in range(1, len(recent)):
            dt = max(1, recent[i][0] - recent[i-1][0])
            d  = np.hypot(recent[i][1]-recent[i-1][1],
                          recent[i][2]-recent[i-1][2]) / dt
            dists.append(d)
        return float(np.mean(dists)) if dists else 0.0

    def _check_velocity_change(self, real_pts) -> "tuple[bool, tuple]":
        if len(real_pts) < 4:
            return False, (0., 0.)

        mid   = max(2, len(real_pts)//2)
        old   = real_pts[:mid]
        new   = real_pts[mid:]

        def vel(seg):
            if len(seg) < 2:
                return np.array([0., 0.])
            dt = max(1, seg[-1][0]-seg[0][0])
            return np.array([(seg[-1][1]-seg[0][1])/dt,
                             (seg[-1][2]-seg[0][2])/dt])

        v1, v2     = vel(old), vel(new)
        s1, s2     = np.linalg.norm(v1), np.linalg.norm(v2)
        spd_ratio  = s2 / max(s1, 0.1)

        angle = 0.0
        if s1 > 0.5 and s2 > 0.5:
            cos_a = np.dot(v1, v2) / (s1*s2)
            angle = np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

        dir_change = angle > 30
        spd_change = spd_ratio > 1.5 or spd_ratio < 0.5
        moving     = s2 > self.vel_threshold * 0.8

        ok = (dir_change or spd_change) and moving
        if self.debug and ok:
            logger.debug(
                f"  VelChg: angle={angle:.0f}° ratio={spd_ratio:.2f}")
        return ok, tuple(v2.tolist())

    def _is_smooth(self, real_pts) -> bool:
        if len(real_pts) < 4:
            return True
        jumps = []
        recent = real_pts[-8:]
        for i in range(1, len(recent)):
            dt = max(1, recent[i][0]-recent[i-1][0])
            jumps.append(np.hypot(recent[i][1]-recent[i-1][1],
                                  recent[i][2]-recent[i-1][2]) / dt)
        if len(jumps) < 2:
            return True
        mx, mn = max(jumps), min(jumps)
        if mn > 0 and mx/mn > 5.0:
            logger.debug(f"  Not smooth: ratio={mx/mn:.1f}")
            return False
        return True

    def _nearest_player(self, ball_pos, players):
        if not players:
            return None
        return min(players,
                   key=lambda p: np.hypot(
                       p["center"][0]-ball_pos[0],
                       p["center"][1]-ball_pos[1]))

    def _classify(self, ball_pos, player, velocity, frame_num):
        vx, vy = velocity
        px, py = player["center"]
        bx, by = ball_pos
        speed  = np.hypot(vx, vy)
        t      = self.vel_threshold

        near  = py > self.fh * 0.55
        atnet = self.fh*0.25 < py < self.fh*0.55
        far   = py < self.fh*0.30

        if vy < -t*1.5 and speed < t*5:
            return ShotType.LOB, 0.68

        if speed > t*6 and atnet:
            return ShotType.SMASH, 0.74

        if atnet and speed > t*2:
            return ShotType.VOLLEY, 0.70

        rel_x      = bx - px
        left_side  = px < self.fw * 0.5

        if abs(rel_x) < self.fw * 0.015:
            return (ShotType.DRIVE, 0.58) if speed > t*3 \
                   else (ShotType.UNKNOWN, 0.0)

        shot = (ShotType.FOREHAND if (left_side and rel_x > 0)
                               or (not left_side and rel_x < 0)
                else ShotType.BACKHAND)

        conf = min(0.74, 0.52 + abs(rel_x)/self.fw*2.5)
        return shot, conf

    def print_debug_summary(self):
        c = self._c
        t = max(c["frames"], 1)
        print("\n" + "="*58)
        print("  SHOT CLASSIFIER GATE BREAKDOWN")
        print("="*58)
        print(f"  Frames:              {c['frames']}")
        print(f"  Ball positions:      {c['ball']} ({c['ball']/t*100:.1f}%)")
        print(f"  Blocked cooldown:    {c['cooldown']}")
        print(f"  Blocked short traj:  {c['short']}")
        print(f"  Blocked too slow:    {c['slow']}")
        print(f"  Blocked no vel chg:  {c['no_vel']}")
        print(f"  Blocked no player:   {c['no_player']}")
        print(f"  Blocked not smooth:  {c['not_smooth']}")
        print(f"  Blocked bad source:  {c['bad_source']}")
        print(f"  ──────────────────────────────")
        print(f"  SHOTS DETECTED:      {c['classified']}")
        print("="*58)

        if c["classified"] == 0 and c["ball"] > 50:
            print("\n  TUNING SUGGESTIONS:")
            if c["slow"] > c["ball"]*0.4:
                print(f"  → Lower min_shot_speed_px to 6 (currently "
                      f"~{self.min_speed:.0f}px/f)")
            if c["no_player"] > c["ball"]*0.3:
                print(f"  → Raise max_player_ball_dist_px to 350")
            if c["not_smooth"] > c["ball"]*0.3:
                print(f"  → Raise diff_threshold to 28 (less noise)")
            if c["no_vel"] > c["ball"]*0.5:
                print(f"  → Lower velocity_change_threshold to 1.0")
        print()

    def get_all_shots(self): return self.shots

    def get_shot_summary(self):
        from collections import Counter
        if not self.shots:
            return {"total_shots": 0}
        counts = Counter(s.shot_type.value for s in self.shots)
        return {"total_shots": len(self.shots),
                "shot_distribution": dict(counts),
                "avg_confidence": round(
                    np.mean([s.confidence for s in self.shots]), 3)}