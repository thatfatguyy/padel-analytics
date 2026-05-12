import cv2
import numpy as np
from collections import deque
from classification.shot_classifier import ShotType

# Color palette (BGR format for OpenCV)
COLORS = {
    "player_1":       (255, 165, 0),      # Orange
    "player_2":       (0, 200, 255),      # Cyan
    "ball":           (0, 255, 0),        # Green
    "trajectory":     (0, 255, 255),      # Yellow
    "forehand":       (0, 255, 0),        # Green
    "backhand":       (255, 100, 0),      # Blue-orange
    "smash":          (0, 0, 255),        # Red
    "serve":          (200, 0, 200),      # Purple
    "volley":         (255, 165, 0),      # Orange
    "lob":            (0, 165, 255),      # Light orange
    "unknown":        (128, 128, 128),    # Gray
    "hud_bg":         (20, 20, 20),       # Dark bg
    "text":           (255, 255, 255),    # White
    "accent":         (0, 215, 255),      # Gold
}

# Font settings
FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX


class VideoAnnotator:
    def __init__(self, frame_width: int = 1280,
                 frame_height: int = 720, fps: float = 30.0):
        self.width = frame_width
        self.height = frame_height
        self.fps = fps

        # Ball trajectory history (stores positions as deque)
        self.ball_trail = deque(maxlen=25)

        # Active shot labels: list of {label, color, frames_remaining}
        self.active_labels = []
        self.label_duration = int(fps * 1.5)    # Show label for 1.5 seconds

        # Running shot counts for HUD
        self.shot_counts = {shot.value: 0 for shot in ShotType}
        self.shot_counts.pop("unknown", None)
        self.frame_count = 0

    def draw_frame(self, frame: np.ndarray,
                   tracking_data: dict,
                   shot_event=None) -> np.ndarray:
    
        self.frame_count += 1
        annotated = frame.copy()

        # 1. Draw player bounding boxes
        for player in tracking_data.get("players", []):
            annotated = self._draw_player(annotated, player)

        # 2. Draw ball
        ball = tracking_data.get("ball")
        if ball:
            self.ball_trail.append(ball["center"])
            annotated = self._draw_ball(annotated, ball)

        # 3. Draw ball trajectory
        annotated = self._draw_trajectory(annotated)

        # 4. Add new shot label if shot detected
        if shot_event and shot_event.shot_type != ShotType.UNKNOWN:
            self._add_shot_label(shot_event)
            self.shot_counts[shot_event.shot_type.value] = \
                self.shot_counts.get(shot_event.shot_type.value, 0) + 1

        # 5. Draw active shot labels
        annotated = self._draw_shot_labels(annotated)

        # 6. Draw HUD
        annotated = self._draw_hud(annotated)

        # 7. Frame counter
        annotated = self._draw_frame_counter(annotated)

        return annotated

    def _draw_player(self, frame: np.ndarray, player: dict) -> np.ndarray:
        x1, y1, x2, y2 = player["bbox"]
        role = player.get("role", "Player")
        track_id = player.get("track_id", -1)
        conf = player.get("confidence", 0)

        # Choose color based on role
        color = COLORS["player_1"] if "1" in role else COLORS["player_2"]

        # Draw bounding box (thick for main player)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Corner accents (looks more professional than plain box)
        corner_len = 20
        thickness = 3
        # Top-left corner
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness)

        # Label background
        label = f"#{track_id} {role}"
        label_size = cv2.getTextSize(label, FONT_SMALL, 0.55, 1)[0]
        cv2.rectangle(frame,
                       (x1, y1 - label_size[1] - 8),
                       (x1 + label_size[0] + 6, y1),
                       color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4),
                    FONT_SMALL, 0.55, (0, 0, 0), 1)

        return frame

    def _draw_ball(self, frame: np.ndarray, ball: dict) -> np.ndarray:
        cx, cy = ball["center"]
        conf = ball.get("confidence", 0)

        # Outer glow ring
        cv2.circle(frame, (cx, cy), 14, (0, 200, 0), 1)
        # Main circle
        cv2.circle(frame, (cx, cy), 8, COLORS["ball"], -1)
        # Bright center
        cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1)

        # Confidence text
        cv2.putText(frame, f"{conf:.0%}", (cx + 12, cy - 8),
                    FONT_SMALL, 0.4, COLORS["ball"], 1)

        return frame

    def _draw_trajectory(self, frame: np.ndarray) -> np.ndarray:
        """Draw fading ball trajectory line."""
        trail = list(self.ball_trail)
        if len(trail) < 2:
            return frame

        for i in range(1, len(trail)):
            if trail[i - 1] is None or trail[i] is None:
                continue

            # Fade: older positions are more transparent (thinner line)
            alpha = i / len(trail)
            thickness = max(1, int(3 * alpha))
            color_intensity = int(255 * alpha)
            color = (0, color_intensity, color_intensity)  # Fading cyan

            cv2.line(frame, trail[i - 1], trail[i], color, thickness)

        return frame

    def _add_shot_label(self, shot_event):
        self.active_labels.append({
            "text": shot_event.shot_type.value.upper(),
            "player": shot_event.player_id,
            "position": shot_event.player_position,
            "color": COLORS.get(shot_event.shot_type.value, COLORS["unknown"]),
            "frames_remaining": self.label_duration,
            "confidence": shot_event.confidence
        })

    def _draw_shot_labels(self, frame: np.ndarray) -> np.ndarray:
        new_labels = []

        for label_data in self.active_labels:
            if label_data["frames_remaining"] <= 0:
                continue

            new_labels.append(label_data)
            label_data["frames_remaining"] -= 1

            # Calculate alpha (fade effect)
            alpha = label_data["frames_remaining"] / self.label_duration
            px, py = label_data["position"]

            # Float upward as it fades
            offset_y = int((self.label_duration - label_data["frames_remaining"]) * 0.5)
            text_y = max(50, py - 80 - offset_y)

            # Scale font size with alpha
            font_scale = max(0.5, 1.2 * alpha)
            thickness = max(1, int(2 * alpha))

            # Draw shadow for readability
            color = label_data["color"]
            text = label_data["text"]

            # Shadow
            cv2.putText(frame, text, (px - 2, text_y + 2),
                        FONT, font_scale, (0, 0, 0), thickness + 1)
            # Main text
            cv2.putText(frame, text, (px, text_y),
                        FONT, font_scale, color, thickness)

            # Confidence bar below text
            bar_w = int(80 * label_data["confidence"] * alpha)
            cv2.rectangle(frame, (px - 40, text_y + 8),
                           (px - 40 + bar_w, text_y + 14), color, -1)

        self.active_labels = new_labels
        return frame

    def _draw_hud(self, frame: np.ndarray) -> np.ndarray:
        hud_x, hud_y = 15, 15
        hud_w, hud_h = 200, 30 + len(self.shot_counts) * 22 + 10
        line_h = 22

        # Semi-transparent dark background
        overlay = frame.copy()
        cv2.rectangle(overlay, (hud_x - 5, hud_y - 5),
                       (hud_x + hud_w, hud_y + hud_h),
                       COLORS["hud_bg"], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(frame, "SHOT STATS", (hud_x + 5, hud_y + 16),
                    FONT_SMALL, 0.55, COLORS["accent"], 1)

        # Divider line
        cv2.line(frame, (hud_x, hud_y + 22),
                  (hud_x + hud_w - 10, hud_y + 22),
                  COLORS["accent"], 1)

        # Shot counts
        y = hud_y + 22 + line_h
        for shot_name, count in sorted(self.shot_counts.items()):
            color = COLORS.get(shot_name, COLORS["text"])
            text = f"{shot_name.capitalize():12s}: {count}"
            cv2.putText(frame, text, (hud_x + 5, y),
                        FONT_SMALL, 0.45, color, 1)
            y += line_h

        return frame

    def _draw_frame_counter(self, frame: np.ndarray) -> np.ndarray:
        text = f"Frame: {self.frame_count}"
        text_size = cv2.getTextSize(text, FONT_SMALL, 0.45, 1)[0]
        x = self.width - text_size[0] - 15
        y = self.height - 10
        cv2.putText(frame, text, (x, y),
                    FONT_SMALL, 0.45, (150, 150, 150), 1)
        return frame