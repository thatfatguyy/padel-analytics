"""
Usage: python main.py --video path/to/match.mp4
       python main.py --video path/to/match.mp4 --no-display
"""

import cv2, argparse, yaml, time, logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-28s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S")
logging.getLogger("classification.shot_classifier").setLevel(logging.DEBUG)
logging.getLogger("detection.ball_detector").setLevel(logging.DEBUG)

logger = logging.getLogger("main")

from ultralytics import YOLO
from tracking.tracker import PadelTracker
from classification.shot_classifier import ShotClassifier
from analytics.analytics_engine import AnalyticsEngine
from analytics.exporter import DataExporter
from visualization.annotator import VideoAnnotator


def get_info(path):
    cap = cv2.VideoCapture(path)
    i = {"fps":    cap.get(cv2.CAP_PROP_FPS),
         "width":  int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
         "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
         "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    i["duration"] = i["frames"] / i["fps"]
    cap.release()
    return i


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",       required=True)
    p.add_argument("--config",      default="configs/config.yaml")
    p.add_argument("--no-display",  action="store_true")
    p.add_argument("--output-name", default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if not Path(args.video).exists():
        logger.error(f"Not found: {args.video}"); return

    vi = get_info(args.video)
    fps, W, H = vi["fps"], vi["width"], vi["height"]
    logger.info(f"{W}x{H} @ {fps:.0f}fps | {vi['frames']}f | {vi['duration']:.1f}s")

    model      = YOLO(cfg["model"]["weights"])
    tracker    = PadelTracker(model, cfg)
    classifier = ShotClassifier(fps=fps, frame_width=W, frame_height=H,
                                config_path=args.config)
    analytics  = AnalyticsEngine(video_fps=fps, video_duration=vi["duration"])
    exporter   = DataExporter(output_dir="outputs")
    annotator  = VideoAnnotator(frame_width=W, frame_height=H, fps=fps)

    #Initialise BEFORE main loop
    cap0 = cv2.VideoCapture(args.video)
    ret, first = cap0.read()
    if not ret:
        logger.error("Cannot read first frame"); return

    logger.info("Building court/static masks and warming up BG model...")
    tracker.initialize(first, cap0, resize_wh=(W, H))
    cap0.release()

    #Output
    name = args.output_name or Path(args.video).stem
    Path("outputs/videos").mkdir(parents=True, exist_ok=True)
    out  = f"outputs/videos/{name}_annotated.mp4"
    wr   = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W,H))

    #Main loop
    cap   = cv2.VideoCapture(args.video)
    skip  = cfg.get("video", {}).get("frame_skip", 1)
    fidx  = 0
    t0    = time.time()

    with tqdm(total=vi["frames"], desc="Processing", unit="f") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret: break
            fidx += 1
            pbar.update(1)

            if skip > 1 and fidx % skip != 0:
                continue

            tracking = tracker.track_frame(frame)
            shot     = classifier.update(
                ball_data=tracking["ball"],
                players=tracking["players"],
                frame_number=fidx)

            if shot:
                analytics.update(shot)

            annotated = annotator.draw_frame(frame, tracking, shot)
            wr.write(annotated)

            if not args.no_display:
                disp = cv2.resize(annotated, (1280,720)) if W>1280 else annotated
                cv2.imshow("Padel Analytics — Q to quit", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release(); wr.release(); cv2.destroyAllWindows()
    elapsed = time.time() - t0
    logger.info(f"Done: {fidx}f in {elapsed:.1f}s ({fidx/elapsed:.1f}fps)")

    tracker.print_ball_stats()
    classifier.print_debug_summary()

    shots  = classifier.get_all_shots()
    report = analytics.generate_report()
    exporter.export_shots_csv(shots, f"{name}_shots.csv")
    exporter.export_report_json(report, f"{name}_report.json")
    exporter.export_shots_json(shots,   f"{name}_shots_raw.json")

    dist = report.get("shot_distribution", {})
    print("\n" + "="*50)
    print(f"  Total shots: {report.get('summary',{}).get('total_shots',0)}")
    for st, info in sorted(dist.items()):
        print(f"  {st:12s}: {info['count']:3d}  {'█'*info['count']}")
    print(f"\n  Output: {out}")
    print("="*50)


if __name__ == "__main__":
    main()