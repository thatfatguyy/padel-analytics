"""
Analytics Engine — Aggregates shot events into statistics.

Produces:
  - Total shot counts per type
  - Per-player statistics
  - Shot timeline
  - Rally analysis
  - Forehand/backhand ratio
"""

import numpy as np
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from classification.shot_classifier import ShotEvent, ShotType
from utils.logger import get_logger

logger = get_logger(__name__)


class AnalyticsEngine:
    """
    Aggregates and analyzes shot events from the classifier.
    
    Call update() every time a shot is detected.
    Call generate_report() at the end for full stats.
    """

    def __init__(self, video_fps: float = 30.0,
                 video_duration: float = 0.0):
        self.fps = video_fps
        self.video_duration = video_duration

        self.shots: list[ShotEvent] = []
        self.rally_shots = []       # Shots in current rally
        self.rallies = []           # Completed rallies
        self.last_shot_frame = -999
        self.rally_gap_frames = int(video_fps * 3) if video_fps else 90  # 3s gap = new rally

        logger.info("Analytics engine initialized")

    def update(self, shot: ShotEvent):
        """Add a shot event to the analytics buffer."""
        self.shots.append(shot)

        # Rally detection: shots within 3 seconds belong to same rally
        if shot.frame_number - self.last_shot_frame > self.rally_gap_frames:
            if self.rally_shots:
                self.rallies.append(list(self.rally_shots))
            self.rally_shots = []

        self.rally_shots.append(shot)
        self.last_shot_frame = shot.frame_number

    def generate_report(self) -> dict:
        """
        Generate comprehensive analytics report.
        
        Returns complete statistics dictionary.
        """
        if not self.shots:
            logger.warning("No shots detected — empty report")
            return {"error": "No shots detected"}

        # Finalize last rally
        if self.rally_shots:
            self.rallies.append(list(self.rally_shots))

        report = {
            "summary": self._summary_stats(),
            "shot_distribution": self._shot_distribution(),
            "player_stats": self._player_stats(),
            "timeline": self._shot_timeline(),
            "rally_stats": self._rally_stats(),
            "forehand_backhand_ratio": self._fh_bh_ratio(),
            "confidence_stats": self._confidence_stats()
        }

        logger.info(f"Report generated: {report['summary']['total_shots']} shots")
        return report

    def _summary_stats(self) -> dict:
        return {
            "total_shots": len(self.shots),
            "total_rallies": len(self.rallies),
            "video_duration_seconds": round(self.video_duration, 1),
            "shots_per_minute": round(
                len(self.shots) / max(self.video_duration / 60, 0.1), 1
            ),
            "most_common_shot": Counter(
                s.shot_type.value for s in self.shots
            ).most_common(1)[0][0] if self.shots else "N/A"
        }

    def _shot_distribution(self) -> dict:
        counts = Counter(s.shot_type.value for s in self.shots)
        total = len(self.shots)
        return {
            shot: {
                "count": count,
                "percentage": round(count / total * 100, 1)
            }
            for shot, count in counts.items()
        }

    def _player_stats(self) -> dict:
        player_shots = defaultdict(list)
        for shot in self.shots:
            player_shots[shot.player_id].append(shot)

        stats = {}
        for player_id, shots in player_shots.items():
            type_counts = Counter(s.shot_type.value for s in shots)
            avg_conf = np.mean([s.confidence for s in shots])

            fh = type_counts.get("forehand", 0)
            bh = type_counts.get("backhand", 0)
            fh_bh_ratio = round(fh / max(bh, 1), 2)

            stats[player_id] = {
                "total_shots": len(shots),
                "shot_types": dict(type_counts),
                "avg_confidence": round(avg_conf, 3),
                "forehand_backhand_ratio": fh_bh_ratio,
                "dominant_shot": type_counts.most_common(1)[0][0]
            }

        return stats

    def _shot_timeline(self) -> list:
        """Return shots sorted by timestamp for timeline visualization."""
        return [
            {
                "frame": s.frame_number,
                "timestamp": s.timestamp,
                "shot_type": s.shot_type.value,
                "player_id": s.player_id,
                "confidence": s.confidence,
                "ball_x": s.ball_position[0],
                "ball_y": s.ball_position[1]
            }
            for s in sorted(self.shots, key=lambda x: x.frame_number)
        ]

    def _rally_stats(self) -> dict:
        if not self.rallies:
            return {}

        lengths = [len(r) for r in self.rallies]
        return {
            "total_rallies": len(self.rallies),
            "avg_rally_length": round(np.mean(lengths), 1),
            "max_rally_length": max(lengths),
            "min_rally_length": min(lengths),
            "longest_rally_shots": [
                s.shot_type.value
                for s in max(self.rallies, key=len)
            ]
        }

    def _fh_bh_ratio(self) -> dict:
        fh = sum(1 for s in self.shots if s.shot_type == ShotType.FOREHAND)
        bh = sum(1 for s in self.shots if s.shot_type == ShotType.BACKHAND)
        total_ground = fh + bh

        return {
            "forehand_count": fh,
            "backhand_count": bh,
            "ratio": round(fh / max(bh, 1), 2),
            "forehand_pct": round(fh / max(total_ground, 1) * 100, 1),
            "backhand_pct": round(bh / max(total_ground, 1) * 100, 1)
        }

    def _confidence_stats(self) -> dict:
        confs = [s.confidence for s in self.shots]
        return {
            "mean_confidence": round(np.mean(confs), 3),
            "min_confidence": round(min(confs), 3),
            "max_confidence": round(max(confs), 3),
            "high_confidence_shots": sum(1 for c in confs if c > 0.75),
            "low_confidence_shots": sum(1 for c in confs if c < 0.50)
        }