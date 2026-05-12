"""
Usage:
    python diagnose.py --video your_video.mp4
"""

import cv2
import numpy as np
import argparse
import sys
from pathlib import Path
from collections import deque

def test_stage_1_video(video_path):
    print("\n" + "="*60)
    print("STAGE 1: Video Loading")
    print("="*60)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  FAIL: Cannot open video: {video_path}")
        return None

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur    = frames / fps if fps else 0

    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("  FAIL: Could not read first frame")
        return None

    print(f"  OK: {width}x{height} @ {fps:.1f}fps")
    print(f"      {frames} frames, {dur:.1f}s duration")
    print(f"      Frame dtype: {frame.dtype}, shape: {frame.shape}")
    return {"fps": fps, "width": width, "height": height,
            "frames": frames, "duration": dur}


def test_stage_2_yolo_persons(video_path):
    print("\n" + "="*60)
    print("STAGE 2: YOLO Person Detection")
    print("="*60)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("  FAIL: ultralytics not installed. Run: pip install ultralytics")
        return False

    model = YOLO("yolov8n.pt")
    cap   = cv2.VideoCapture(video_path)
    person_frames = 0
    tested = 0

    # Test 10 frames spread across the video
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    test_frames = [int(total * i / 10) for i in range(10)]

    for idx in test_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.resize(frame, (1280, 720))
        results = model(frame, conf=0.3, classes=[0], verbose=False)
        tested += 1
        persons = len(results[0].boxes) if results[0].boxes else 0
        if persons > 0:
            person_frames += 1
        print(f"  Frame {idx:5d}: {persons} persons detected")

    cap.release()
    pct = person_frames / max(tested, 1) * 100
    print(f"\n  Persons found in {person_frames}/{tested} frames ({pct:.0f}%)")

    if person_frames == 0:
        print("  FAIL: No persons detected at all!")
        print("        → Check if the video shows people clearly")
        print("        → Try a different video file")
        return False
    elif pct < 50:
        print("  WARN: Persons detected in less than half of frames")
        print("        → Camera angle may be too steep/distant")
    else:
        print("  OK: Person detection working")
    return True


def test_stage_3_ball_detection(video_path):
    print("\n" + "="*60)
    print("STAGE 3: Ball Detection (CRITICAL)")
    print("="*60)

    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Test at many confidence levels
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    test_frames = [int(total * i / 20) for i in range(20)]

    results_by_conf = {t: 0 for t in thresholds}
    total_tested = 0

    for idx in test_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (1280, 720))
        total_tested += 1

        for t in thresholds:
            r = model(frame, conf=t, classes=[32], verbose=False)
            if r[0].boxes and len(r[0].boxes) > 0:
                results_by_conf[t] += 1

    cap.release()

    print(f"  Tested {total_tested} frames:")
    best_conf = None
    for t in thresholds:
        found = results_by_conf[t]
        pct   = found / max(total_tested, 1) * 100
        bar   = "█" * int(pct / 5)
        mark  = " ← USE THIS" if pct >= 20 and best_conf is None else ""
        print(f"  conf={t:.2f}: {found:2d}/{total_tested} ({pct:5.1f}%) {bar}{mark}")
        if pct >= 20 and best_conf is None:
            best_conf = t

    if best_conf is None:
        print("\n  FAIL: Ball NOT detected at ANY confidence level.")
        print("        YOLOv8 COCO 'sports_ball' cannot see padel balls.")
        print("        → This is the root cause of 0 shots detected.")
        print("        → See Stage 3b below for the fix.")
        return False
    else:
        print(f"\n  OK: Ball detected. Recommended conf threshold: {best_conf}")
        return True


def test_stage_3b_color_detection(video_path):
    print("\n" + "="*60)
    print("STAGE 3b: Color-Based Ball Detection (Fallback)")
    print("="*60)

    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    test_frames = [int(total * i / 20) for i in range(20)]
    found_count = 0
    total_tested = 0

    # Try several HSV ranges for padel ball (yellow-green to yellow)
    color_ranges = [
        ("yellow-green", np.array([25, 80, 80]),  np.array([65, 255, 255])),
        ("yellow",       np.array([20, 100, 100]), np.array([35, 255, 255])),
        ("bright-green", np.array([35, 80, 80]),   np.array([75, 255, 255])),
    ]

    for idx in test_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (1280, 720))
        total_tested += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        for name, lo, hi in color_ranges:
            mask = cv2.inRange(hsv, lo, hi)
            kernel = np.ones((5,5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
            valid = [c for c in contours if 30 < cv2.contourArea(c) < 8000]
            if valid:
                found_count += 1
                break

    cap.release()
    pct = found_count / max(total_tested, 1) * 100
    print(f"  Color detection: {found_count}/{total_tested} frames ({pct:.0f}%)")

    if pct > 15:
        print("  OK: Color fallback CAN detect the ball.")
        print("      → Use ColorBallDetector (code below)")
        return True
    else:
        print("  WARN: Color detection also weak.")
        print("  → Ball may be white, or court color is similar to ball")
        print("  → Check: what color is the ball in your video?")

        # Save a sample frame for visual inspection
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (1280, 720))
            out_path = "outputs/sample_frame.jpg"
            Path("outputs").mkdir(exist_ok=True)
            cv2.imwrite(out_path, frame)
            print(f"\n  Saved sample frame → {out_path}")
            print("  Open it and check what color the ball is.")
        cap.release()
        return False


def test_stage_4_trajectory(video_path):
    print("\n" + "="*60)
    print("STAGE 4: Ball Trajectory Building")
    print("="*60)

    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    cap   = cv2.VideoCapture(video_path)

    # Read 100 consecutive frames from middle of video
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)

    positions = []
    gaps = 0

    for i in range(100):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (1280, 720))

        r = model(frame, conf=0.15, classes=[32], verbose=False)
        if r[0].boxes and len(r[0].boxes) > 0:
            b = r[0].boxes[0]
            x1,y1,x2,y2 = b.xyxy[0].cpu().numpy().astype(int)
            cx, cy = (x1+x2)//2, (y1+y2)//2
            positions.append((i, cx, cy))
        else:
            gaps += 1

    cap.release()

    detection_rate = len(positions) / 100 * 100
    print(f"  Ball detected in {len(positions)}/100 frames ({detection_rate:.0f}%)")
    print(f"  Missing frames (gaps): {gaps}")

    if len(positions) < 4:
        print("\n  FAIL: Cannot build trajectory — ball barely detected.")
        print("        Shot classifier needs 4+ consecutive positions.")
        print("        Root cause confirmed: use fix below.")
        return False

    # Check if velocity changes exist (simulate classifier)
    if len(positions) >= 6:
        vels = []
        for i in range(1, len(positions)):
            dx = positions[i][1] - positions[i-1][1]
            dy = positions[i][2] - positions[i-1][2]
            vels.append((dx, dy))

        speeds = [np.hypot(v[0], v[1]) for v in vels]
        max_speed = max(speeds)
        avg_speed = np.mean(speeds)
        print(f"\n  Ball speeds — avg: {avg_speed:.1f}px/frame, "
              f"max: {max_speed:.1f}px/frame")

        diag = np.sqrt(1280**2 + 720**2)
        scaled_thresh = 2.5 * (diag / 1469)
        print(f"  Current vel_threshold: {scaled_thresh:.1f}px/frame")

        if max_speed < scaled_thresh:
            print(f"\n  FAIL: Max ball speed ({max_speed:.1f}) < threshold "
                  f"({scaled_thresh:.1f})")
            print("        Ball is moving too slowly in this video.")
            print(f"        → Set velocity_change_threshold: "
                  f"{max_speed * 0.4:.1f} in config.yaml")
        else:
            print("  OK: Ball speeds sufficient for shot detection")

    return len(positions) >= 4


def print_fix(yolo_ok, color_ok):
    print("\n" + "="*60)
    print("DIAGNOSIS COMPLETE — RECOMMENDED FIX")
    print("="*60)

    if not yolo_ok and color_ok:
        print("""
PROBLEM: YOLOv8 cannot detect the padel ball (wrong training data).
         Color detection works as fallback.

FIX: Replace ball detection with ColorBallDetector.

Add this class to detection/ball_detector.py and use it in
main.py instead of relying on YOLO for ball detection:
""")

    elif not yolo_ok and not color_ok:
        print("""
PROBLEM: Neither YOLO nor color detection can find the ball.

LIKELY CAUSES:
  1. Ball is white (common in indoor padel) — needs different HSV range
  2. Camera too far — ball is <5px and invisible at this resolution
  3. Video quality too low / heavy compression

FIXES:
  1. Open outputs/sample_frame.jpg and check the ball color
  2. If white ball: use HSV range [0,0,200] to [180,30,255]
  3. If ball is tiny: record closer or use higher resolution
  4. Try yolov8s.pt (more accurate than nano):
     Change weights: "yolov8s.pt" in config.yaml
""")
    else:
        print("""
PROBLEM: Ball detection works but shots still not classified.

Check these in order:
  1. Lower velocity_change_threshold in config.yaml to 1.0
  2. Ensure frame_skip is 1 or 2 (not higher)
  3. The ball may be detected but classifier thresholds too strict
  4. Run with LOG_LEVEL=DEBUG to see per-frame classifier output
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    args = parser.parse_args()

    if not Path(args.video).exists():
        print(f"ERROR: Video not found: {args.video}")
        sys.exit(1)

    Path("outputs").mkdir(exist_ok=True)

    info     = test_stage_1_video(args.video)
    if info is None:
        sys.exit(1)

    persons  = test_stage_2_yolo_persons(args.video)
    yolo_ok  = test_stage_3_ball_detection(args.video)
    color_ok = test_stage_3b_color_detection(args.video)

    if yolo_ok:
        test_stage_4_trajectory(args.video)

    print_fix(yolo_ok, color_ok)