import cv2
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO
import logging, sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detection.ball_detector import MotionBallDetector, CourtMaskBuilder, StaticMaskBuilder

logger = logging.getLogger(__name__)


class PadelTracker:

    def __init__(self, model: YOLO, config: dict):
        self.model       = model
        self.cfg         = config
        self.frame_count = 0

        self.track_history = defaultdict(lambda: deque(maxlen=60))
        self.player_roles  = {}

        bd = config.get("ball_detector", {})
        self.ball_detector = MotionBallDetector(
            diff_threshold = bd.get("diff_threshold",  20),
            bg_history     = bd.get("bg_history",     100),
        )

        self.court_mask_builder  = CourtMaskBuilder()
        self.static_mask_builder = StaticMaskBuilder()
        self.court_mask  = None
        self.static_mask = None

    def initialize(self, first_frame: np.ndarray,
                   cap: cv2.VideoCapture,
                   resize_wh: tuple = None):
        """Build court + static masks, warm up BG model."""
        h, w = first_frame.shape[:2]

        # Court mask (blue surface)
        self.court_mask = self.court_mask_builder.build(first_frame)
        self.court_mask_builder.verify(self.court_mask, first_frame.shape)

        # Static mask (court lines — white, never move)
        self.static_mask = self.static_mask_builder.build(first_frame)
        logger.info(f"Static mask (court lines): "
                    f"{cv2.countNonZero(self.static_mask)} px")

        self.ball_detector.court_mask  = self.court_mask
        self.ball_detector.static_mask = self.static_mask
        self.ball_detector.set_frame_size(w, h)

        warmup = self.cfg.get("ball_detector", {}).get("warmup_frames", 60)
        self.ball_detector.warmup(cap, n_frames=warmup, resize_wh=resize_wh)

        logger.info("Tracker initialised")

    def track_frame(self, frame: np.ndarray) -> dict:
        self.frame_count += 1

        #YOLO players
        results = self.model.track(
            frame,
            persist = True,
            tracker = "bytetrack.yaml",
            conf    = self.cfg["model"]["confidence"],
            iou     = self.cfg["model"]["iou_threshold"],
            classes = [0],
            verbose = False
        )

        players       = []
        player_bboxes = []

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                tid    = int(box.id[0]) if box.id is not None else -1
                bbox   = box.xyxy[0].cpu().numpy().astype(int).tolist()
                center = ((bbox[0]+bbox[2])//2, (bbox[1]+bbox[3])//2)
                player_bboxes.append(bbox)

                if tid != -1:
                    self.track_history[tid].append(center)

                players.append({
                    "track_id":         tid,
                    "bbox":             bbox,
                    "center":           center,
                    "confidence":       float(box.conf[0]),
                    "position_history": list(self.track_history[tid]),
                    "role": self._assign_role(tid, center, frame.shape)
                })

        #Ball: motion detection with player exclusion
        ball = self.ball_detector.detect(frame, player_bboxes=player_bboxes)

        if self.frame_count % 300 == 0:
            self.ball_detector.print_stats()

        players.sort(key=lambda p: p["center"][0])

        return {
            "players":     players,
            "ball":        ball,
            "frame_count": self.frame_count,
            "court_mask":  self.court_mask,
        }

    def _assign_role(self, track_id, center, shape) -> str:
        if track_id not in self.player_roles:
            hy = shape[0] // 2
            hx = shape[1] // 2
            self.player_roles[track_id] = (
                "Player_1" if (center[1] > hy and center[0] < hx) else
                "Player_2" if (center[1] > hy and center[0] >= hx) else
                "Player_3" if center[0] < hx else "Player_4"
            )
        return self.player_roles[track_id]

    def print_ball_stats(self):
        self.ball_detector.print_stats()