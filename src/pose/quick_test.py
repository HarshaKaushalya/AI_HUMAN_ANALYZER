import argparse
from typing import List, Tuple

import cv2

from src.pose import ActivityRecognizer, PoseAnalyzer


def run_activity_timeline(
    video_path: str,
    model_dir: str = "assets/models",
    model_name: str = "",
    pose_interval: int = 2,
    analysis_width: int = 512,
) -> List[Tuple[float, str, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    pose_interval = max(1, int(pose_interval))

    pose = PoseAnalyzer(
        model_dir=model_dir,
        model_name=model_name or None,
        analysis_width=analysis_width,
    )
    activity = ActivityRecognizer()

    if not pose.ok:
        print(f"[pose] disabled: {pose.reason}")
        cap.release()
        return []

    timeline: List[Tuple[float, str, float]] = []
    frame_i = 0
    last_label = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_i += 1

        if frame_i == 1 or frame_i % pose_interval == 0:
            pose_info = pose.analyze(frame)
        else:
            pose_info = pose.last_result

        act = activity.classify(pose_info)
        label = str(act.get("Activity", "unknown"))
        conf = float(act.get("ActivityConf", 0.0))
        t_s = (frame_i - 1) / max(1.0, fps)

        if label != last_label:
            print(f"{t_s:7.2f}s | {label:8s} | conf={conf:.2f}")
            timeline.append((t_s, label, conf))
            last_label = label

    cap.release()
    return timeline


def main():
    parser = argparse.ArgumentParser(description="Quick activity timeline test")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--model-dir", default="assets/models", help="Directory containing pose .task model")
    parser.add_argument("--model", default="", help="Optional pose model filename/path")
    parser.add_argument("--pose-interval", type=int, default=2, help="Run pose inference every N frames")
    parser.add_argument("--analysis-width", type=int, default=512, help="Pose analysis resize width")
    args = parser.parse_args()

    timeline = run_activity_timeline(
        video_path=args.video,
        model_dir=args.model_dir,
        model_name=args.model,
        pose_interval=args.pose_interval,
        analysis_width=args.analysis_width,
    )
    print(f"\nDetected {len(timeline)} activity transitions.")


if __name__ == "__main__":
    main()
