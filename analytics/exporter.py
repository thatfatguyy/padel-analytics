"""
Data Exporter — Saves analytics results to JSON and CSV.
"""

import json
import csv
import pandas as pd
from pathlib import Path
from datetime import datetime
from classification.shot_classifier import ShotEvent
from utils.logger import get_logger

logger = get_logger(__name__)


class DataExporter:
    """Exports shot data and analytics to structured file formats."""

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.json_dir = self.output_dir / "json"
        self.csv_dir = self.output_dir / "csv"

        # Create output directories
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.csv_dir.mkdir(parents=True, exist_ok=True)

    def export_shots_csv(self, shots: list[ShotEvent],
                          filename: str = None) -> str:
        """
        Export all shot events to CSV.
        
        CSV columns:
          frame, timestamp, shot_type, player_id,
          confidence, ball_x, ball_y, player_x, player_y
        """
        if not filename:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"shots_{ts}.csv"

        filepath = self.csv_dir / filename

        rows = []
        for shot in shots:
            rows.append({
                "frame": shot.frame_number,
                "timestamp_sec": shot.timestamp,
                "shot_type": shot.shot_type.value,
                "player_id": shot.player_id,
                "confidence": round(shot.confidence, 4),
                "ball_x": shot.ball_position[0],
                "ball_y": shot.ball_position[1],
                "player_x": shot.player_position[0],
                "player_y": shot.player_position[1],
                "ball_vx": round(shot.ball_velocity[0], 2),
                "ball_vy": round(shot.ball_velocity[1], 2),
                "notes": shot.notes
            })

        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False)
        logger.info(f"Shots CSV saved: {filepath}")
        return str(filepath)

    def export_report_json(self, report: dict,
                            filename: str = None) -> str:
        """Export analytics report to JSON."""
        if not filename:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"report_{ts}.json"

        filepath = self.json_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info(f"Report JSON saved: {filepath}")
        return str(filepath)

    def export_shots_json(self, shots: list[ShotEvent],
                           filename: str = None) -> str:
        """Export raw shot events to JSON (for API consumption)."""
        if not filename:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"shots_raw_{ts}.json"

        filepath = self.json_dir / filename

        data = {
            "total_shots": len(shots),
            "generated_at": datetime.now().isoformat(),
            "shots": [
                {
                    "frame": s.frame_number,
                    "timestamp": s.timestamp,
                    "type": s.shot_type.value,
                    "player": s.player_id,
                    "confidence": round(s.confidence, 4),
                    "ball_pos": {"x": s.ball_position[0],
                                  "y": s.ball_position[1]},
                    "ball_velocity": {"vx": round(s.ball_velocity[0], 2),
                                       "vy": round(s.ball_velocity[1], 2)}
                }
                for s in shots
            ]
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Shots JSON saved: {filepath}")
        return str(filepath)