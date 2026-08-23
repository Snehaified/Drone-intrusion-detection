"""
End-to-end pipeline: video in -> annotated video + risk log out.

    Camera Feed -> YOLO Detection -> ByteTrack -> Trajectory Prediction
    -> Risk Analysis -> (annotated video / dashboard feed)

Run:
    python pipeline.py --weights ../models/best.pt --source video.mp4
"""

import argparse
import json
import cv2
import supervision as sv

from track import DroneTracker
from trajectory import predict_trajectory_for_track
from risk import RiskAnalyzer, example_airport_zones


COLOR_MAP = {
    "green": (0, 200, 0),
    "yellow": (0, 200, 200),
    "red": (0, 0, 220),
}


def run_pipeline(weights_path: str, video_path: str, output_video: str = "../outputs/pipeline_output.mp4",
                  output_log: str = "../outputs/risk_log.jsonl", horizon_seconds: float = 3.0):
    tracker = DroneTracker(weights_path)
    zones = example_airport_zones()
    risk_analyzer = RiskAnalyzer(zones)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    log_entries = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        tracked = tracker.process_frame(frame, frame_idx)
        annotated = box_annotator.annotate(frame.copy(), tracked)

        labels = []
        for i, track_id in enumerate(tracked.tracker_id):
            track_id = int(track_id)
            history = tracker.get_trajectory(track_id)
            predicted = predict_trajectory_for_track(history, horizon_seconds=horizon_seconds, fps=fps)
            confidence = float(tracked.confidence[i]) if tracked.confidence is not None else 1.0
            assessment = risk_analyzer.assess(predicted, track_confidence=confidence, fps=fps)

            labels.append(f"#{track_id} {assessment['risk_level'].upper()}")
            log_entries.append({
                "frame": frame_idx,
                "track_id": track_id,
                **assessment,
            })

            # draw predicted trajectory
            color = COLOR_MAP[assessment["risk_level"]]
            for px, py in predicted[::5]:  # subsample for cleaner viz
                cv2.circle(annotated, (int(px), int(py)), 2, color, -1)

        annotated = label_annotator.annotate(annotated, tracked, labels=labels)
        out.write(annotated)
        frame_idx += 1

    cap.release()
    out.release()

    with open(output_log, "w") as f:
        for entry in log_entries:
            f.write(json.dumps(entry) + "\n")

    high_risk_events = [e for e in log_entries if e["risk_level"] == "red"]
    print(f"Processed {frame_idx} frames.")
    print(f"Tracking summary: {tracker.summary_stats()}")
    print(f"High-risk (red) events logged: {len(high_risk_events)}")
    print(f"Output video: {output_video}")
    print(f"Risk log: {output_log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-video", default="../outputs/pipeline_output.mp4")
    parser.add_argument("--output-log", default="../outputs/risk_log.jsonl")
    parser.add_argument("--horizon", type=float, default=3.0)
    args = parser.parse_args()

    run_pipeline(args.weights, args.source, args.output_video, args.output_log, args.horizon)
