import cv2
import numpy as np
from collections import deque
import logging

logger = logging.getLogger(__name__)


class CourtMaskBuilder:
    """Builds a binary mask of the playable blue court surface."""

    def build(self, frame: np.ndarray) -> np.ndarray:
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Blue court confirmed at HSV(110, 170, 238)
        lo   = np.array([95,  80, 100])
        hi   = np.array([130, 255, 255])
        mask = cv2.inRange(hsv, lo, hi)
        k    = np.ones((15, 15), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
        cnts, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            court = np.zeros_like(mask)
            cv2.fillPoly(court, [max(cnts, key=cv2.contourArea)], 255)
            return cv2.erode(court, np.ones((5, 5), np.uint8))
        return mask

    def verify(self, mask, shape) -> bool:
        pct = cv2.countNonZero(mask) / (shape[0] * shape[1]) * 100
        logger.info(f"Court mask: {pct:.1f}% coverage")
        return pct > 15


class StaticMaskBuilder:

    def build(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # White/bright: low saturation, high value
        lo  = np.array([0,   0,  190])
        hi  = np.array([180, 40, 255])
        mask = cv2.inRange(hsv, lo, hi)
        # Dilate by 3px to handle sub-pixel alignment shifts between frames
        return cv2.dilate(mask, np.ones((3, 3), np.uint8))


class MotionBallDetector:

    def __init__(self,
                 diff_threshold: int   = 20,
                 bg_history:     int   = 100,
                 court_mask:     np.ndarray = None,
                 static_mask:    np.ndarray = None):

        self.diff_threshold = diff_threshold
        self.court_mask     = court_mask
        self.static_mask    = static_mask   # Pre-computed court lines

        # MOG2 background subtractor (secondary signal)
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history        = bg_history,
            varThreshold   = diff_threshold,
            detectShadows  = False
        )

        # Frame buffer: keep last 3 frames for temporal diff
        self.frame_buffer: deque = deque(maxlen=3)

        # Ball state
        self.pos_history: deque = deque(maxlen=30)  # (x, y)
        self.vel_history: deque = deque(maxlen=10)  # (vx, vy) per frame
        self.last_pos    = None
        self.last_vel    = (0.0, 0.0)
        self.miss_count  = 0
        self.MAX_MISS    = 12

        # Frame size (set via set_frame_size)
        self.frame_w = 1920
        self.frame_h = 1080
        self.scale   = 1.0          # vs 1920x1080

        # Permanent exclusion zones (timestamp overlay etc.)
        self.exclude_zones: list = []

        # Kalman filter
        self.kf       = self._init_kalman()
        self.kf_ready = False

        # Stats
        self._s = {"det": 0, "kf": 0, "miss": 0,
                   "rej_player": 0, "rej_speed": 0,
                   "rej_shape": 0, "rej_static": 0}

        logger.info(f"MotionBallDetector | diff_thresh={diff_threshold}")

    # ──────────────────────────────────────────────────────────────
    def set_frame_size(self, w: int, h: int):
        self.frame_w = w
        self.frame_h = h
        self.scale   = (w * h) / (1920 * 1080)

        # Mask the timestamp overlay (top-right ~28% x 10%)
        self.exclude_zones = [
            (int(w * 0.72), 0, w, int(h * 0.10))
        ]
        logger.info(f"Frame size: {w}x{h} | scale={self.scale:.3f}")

    # ──────────────────────────────────────────────────────────────
    def warmup(self, cap: cv2.VideoCapture,
               n_frames: int = 60,
               resize_wh: tuple = None):
    
        start = cap.get(cv2.CAP_PROP_POS_FRAMES)
        fed   = 0
        for _ in range(n_frames):
            ret, frame = cap.read()
            if not ret:
                break
            if resize_wh:
                frame = cv2.resize(frame, resize_wh)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self.bg_sub.apply(frame)
            self.frame_buffer.append(gray)
            fed += 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        logger.info(f"Warmup: {fed} frames fed to background model")

    # ──────────────────────────────────────────────────────────────
    def detect(self,
               frame: np.ndarray,
               player_bboxes: list = None) -> "dict | None":
      
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        #Build motion mask 
        motion = self._build_motion_mask(frame, gray, player_bboxes)

        # Update frame buffer AFTER building diff
        self.frame_buffer.append(gray)

        #Determine search ROI
        roi, roi_mode = self._get_search_roi()

        #Find ball candidates inside ROI
        candidates = self._find_candidates(motion, roi, roi_mode)

        #Pick best candidate
        if not candidates:
            self._s["miss"] += 1
            return self._kalman_predict()

        best = self._pick_best(candidates)

        #Update state
        self._update_state(best["center"])
        self._s["det"] += 1

        return {
            "bbox":        best["bbox"],
            "center":      best["center"],
            "confidence":  min(0.95, 0.55 + best["score"] * 0.40),
            "class_id":    32,
            "source":      "motion",
            "speed":       best.get("dist_from_pred", 0.0),
            "roi_mode":    roi_mode,
        }

    
    def _build_motion_mask(self, frame, gray, player_bboxes):
    
        h, w = gray.shape

        #Temporal diff (primary signal) 
        if len(self.frame_buffer) >= 2:
            # Use frame 2 steps ago for better sensitivity on fast ball
            prev = self.frame_buffer[-2] if len(self.frame_buffer) >= 2 \
                   else self.frame_buffer[-1]
            prev = cv2.resize(prev, (w, h))   # Ensure same size
            diff = cv2.absdiff(gray, prev)
            _, temporal = cv2.threshold(
                diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
        else:
            temporal = np.zeros((h, w), np.uint8)

        #MOG2 (secondary signal)
        mog = self.bg_sub.apply(frame)

        #Combine
        combined = cv2.bitwise_or(temporal, mog)

        #Court mask (keep only court area)
        if self.court_mask is not None:
            cm = cv2.resize(self.court_mask, (w, h))
            combined = cv2.bitwise_and(combined, cm)

        #Remove static court lines
        if self.static_mask is not None:
            sm = cv2.resize(self.static_mask, (w, h))
            combined = cv2.bitwise_and(combined, cv2.bitwise_not(sm))

        #Remove player regions (KEY: 50px padding for shadows)
        if player_bboxes:
            for (x1, y1, x2, y2) in player_bboxes:
                pad = 50
                combined[max(0, y1-pad):min(h, y2+pad),
                          max(0, x1-pad):min(w, x2+pad)] = 0

        #Remove permanent noise zones
        for (zx1, zy1, zx2, zy2) in self.exclude_zones:
            combined[zy1:zy2, zx1:zx2] = 0

        #Morphological cleanup
        k2 = np.ones((2, 2), np.uint8)
        k3 = np.ones((3, 3), np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k3)

        return combined

    
    def _get_search_roi(self) -> "tuple[tuple, str]":
      
        w, h = self.frame_w, self.frame_h

        if self.last_pos is None or self.miss_count > 8:
            return (0, 0, w, h), "full"

        # Predict where ball should be
        pred = self._predict_next_pos()
        if pred is None:
            pred = self.last_pos

        px, py = pred

        # ROI radius scales with miss count and estimated speed
        spd = np.hypot(*self.last_vel)

        if self.miss_count == 0:
            # Just tracked: search near predicted position
            # Radius = max(80, 1.5 × speed) to account for speed uncertainty
            radius = max(80, int(spd * 1.5))
            mode   = "tight"
        elif self.miss_count <= 3:
            # Lost briefly: ball kept moving — expand ROI
            radius = max(150, int(spd * (self.miss_count + 1) * 1.5))
            mode   = "medium"
        else:
            # Lost for a while: use wide search
            radius = max(300, int(spd * self.miss_count * 2))
            mode   = "wide"

        # Clamp to frame
        x1 = max(0, px - radius)
        y1 = max(0, py - radius)
        x2 = min(w, px + radius)
        y2 = min(h, py + radius)

        return (x1, y1, x2, y2), mode

   
    def _find_candidates(self, motion, roi, roi_mode):
        
        x1, y1, x2, y2 = roi

        # Crop motion mask to ROI
        roi_mask = np.zeros_like(motion)
        roi_mask[y1:y2, x1:x2] = motion[y1:y2, x1:x2]

        cnts, _ = cv2.findContours(
            roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Ball size: 4–120 px² at native res (wider range for streaks)
        area_min = max(2.0, 4   * self.scale)
        area_max =          120 * self.scale

        # Aspect ratio: loose inside ROI (ball streak), strict outside
        aspect_min = 0.15 if roi_mode in ("tight", "medium") else 0.40

        candidates = []
        for c in cnts:
            area = cv2.contourArea(c)
            if not (area_min < area < area_max):
                continue

            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            bx, by, bw, bh = cv2.boundingRect(c)

            # Shape: loose aspect ratio allowed
            aspect = min(bw, bh) / max(bw, bh) if max(bw, bh) > 0 else 0
            if aspect < aspect_min:
                self._s["rej_shape"] += 1
                continue

            perim = cv2.arcLength(c, True)
            circ  = 4 * np.pi * area / (perim ** 2) if perim > 0 else 0

            # Distance from predicted position
            pred  = self._predict_next_pos()
            if pred:
                dist_from_pred = np.hypot(cx - pred[0], cy - pred[1])
            else:
                dist_from_pred = 0.0

            # Score: favour circular, correct-sized blobs near prediction
            size_score = 1.0 - abs(area - 25*self.scale) / (60*self.scale)
            size_score = max(0, size_score)
            prox_score = max(0, 1.0 - dist_from_pred / 300) \
                         if self.last_pos else 0.5

            score = circ*0.35 + aspect*0.25 + size_score*0.20 + prox_score*0.20

            candidates.append({
                "center":         (cx, cy),
                "bbox":           [bx, by, bx+bw, by+bh],
                "area":           area,
                "circ":           circ,
                "aspect":         aspect,
                "score":          score,
                "dist_from_pred": dist_from_pred,
            })

        return candidates

    
    def _pick_best(self, candidates):
        """
        Pick the most likely ball candidate.
        Priority: closest to predicted position (physical continuity).
        Fallback: highest composite score.
        """
        if self.last_pos is not None:
            pred   = self._predict_next_pos() or self.last_pos

            # Adaptive max distance based on miss count and speed
            spd = np.hypot(*self.last_vel)
            # Ball can travel up to 2× its speed per frame (acceleration)
            # Allow more distance if we've been missing it
            max_dist = max(150, spd * 2.0 * (self.miss_count + 1))
            max_dist = min(max_dist, 500 * self.scale)

            close = [c for c in candidates
                     if c["dist_from_pred"] <= max_dist]

            if close:
                return min(close, key=lambda c: c["dist_from_pred"])

        # No prior position or nothing close: pick highest score
        return max(candidates, key=lambda c: c["score"])

   
    def _update_state(self, pos: tuple):
        
        if self.last_pos is not None:
            vx = pos[0] - self.last_pos[0]
            vy = pos[1] - self.last_pos[1]
            self.last_vel = (vx, vy)
            self.vel_history.append((vx, vy))

        self.last_pos = pos
        self.miss_count = 0
        self.pos_history.append(pos)
        self._kalman_correct(pos)

    # ──────────────────────────────────────────────────────────────
    def _predict_next_pos(self) -> "tuple | None":
        
        hist = list(self.pos_history)
        if len(hist) < 2:
            return None

        # Use last 3 positions for velocity estimate
        n      = min(3, len(hist))
        recent = hist[-n:]
        vx     = (recent[-1][0] - recent[0][0]) / max(1, n - 1)
        vy     = (recent[-1][1] - recent[0][1]) / max(1, n - 1)
        return (int(recent[-1][0] + vx), int(recent[-1][1] + vy))

    # ──────────────────────────────────────────────────────────────
    def _init_kalman(self) -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix    = np.array(
            [[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        kf.measurementMatrix   = np.array(
            [[1,0,0,0],[0,1,0,0]], np.float32)
        kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.1
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        kf.errorCovPost        = np.eye(4, dtype=np.float32) * 10
        return kf

    def _kalman_correct(self, pos):
        x, y = float(pos[0]), float(pos[1])
        if not self.kf_ready:
            vx, vy = self.last_vel
            self.kf.statePre = np.array([[x],[y],[vx],[vy]], np.float32)
            self.kf_ready    = True
        self.kf.correct(np.array([[x],[y]], np.float32))

    def _kalman_predict(self) -> "dict | None":
        
        self.miss_count += 1
        if not self.kf_ready or self.miss_count > self.MAX_MISS:
            return None
        pred   = self.kf.predict()
        px, py = int(pred[0][0]), int(pred[1][0])
        self._s["kf"] += 1
        return {
            "bbox":       [px-5, py-5, px+5, py+5],
            "center":     (px, py),
            "confidence": max(0.10, 0.45 - self.miss_count * 0.04),
            "class_id":   32,
            "source":     "kalman",
            "speed":      0.0,
            "roi_mode":   "kalman",
        }

    # ──────────────────────────────────────────────────────────────
    def print_stats(self):
        s = self._s
        t = max(sum(s.values()), 1)
        logger.info(
            f"Ball | det={s['det']}({s['det']/t*100:.0f}%) "
            f"kf={s['kf']}({s['kf']/t*100:.0f}%) "
            f"miss={s['miss']}({s['miss']/t*100:.0f}%) | "
            f"rej: player={s['rej_player']} "
            f"speed={s['rej_speed']} shape={s['rej_shape']} "
            f"static={s['rej_static']}"
        )