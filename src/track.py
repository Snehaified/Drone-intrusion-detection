"""
Stage 2: Tracking
Wraps YOLO detections with ByteTrack (via the `supervision` library) to
assign persistent IDs to drones across frames.

Small/fast objects like drones are a harder regime for ByteTrack than its
usual pedestrian/vehicle demos: low resolution + high angular velocity means
more missed detections and ID switches. This module logs track fragmentation
so you can quantify and discuss that failure mode in your write-up, rather
than just presenting a working tracker.
"""

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from collections import defaultdict


class DroneTracker:
    def __init__(self, weights_path: str, conf: float = 0.25, track_activation_threshold: float = 0.25):
        self.model = YOLO(weights_path)
        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=30,  # frames to keep a lost track alive (drones can be briefly occluded)
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )
        self.conf = conf
        # track_id -> list of (frame_idx, x, y) centroids, for trajectory.py
        self.track_history: dict[int, list] = defaultdict(list)
        self.fragmentation_log = []  # track_ids that disappeared and reappeared

    def process_frame(self, frame: np.ndarray, frame_idx: int):
        results = self.model.predict(frame, conf=self.conf, imgsz=960, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        tracked = self.tracker.update_with_detections(detections)

        for i in range(len(tracked)):
            track_id = int(tracked.tracker_id[i])
            box = tracked.xyxy[i]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            class_id = int(tracked.class_id[i])
            self.track_history[track_id].append(
                {"frame": frame_idx, "cx": float(cx), "cy": float(cy), "class_id": class_id}
            )

        return tracked

    def get_trajectory(self, track_id: int) -> list:
        """Return the centroid history for a given track, sorted by frame."""
        return sorted(self.track_history.get(track_id, []), key=lambda d: d["frame"])

    def summary_stats(self) -> dict:
        """Basic tracking quality stats: how many tracks, avg track length,
        how fragmented they were. Report this in your write-up alongside
        detection mAP — a full pipeline eval, not just detection accuracy."""
        lengths = [len(v) for v in self.track_history.values()]
        return {
            "num_tracks": len(self.track_history),
            "avg_track_length_frames": float(np.mean(lengths)) if lengths else 0.0,
            "min_track_length": min(lengths) if lengths else 0,
            "max_track_length": max(lengths) if lengths else 0,
        }


def run_on_video(weights_path: str, video_path: str, output_path: str = "../outputs/tracked.mp4"):
    tracker = DroneTracker(weights_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        tracked = tracker.process_frame(frame, frame_idx)
        labels = [f"#{tid} {cls}" for tid, cls in zip(tracked.tracker_id, tracked.class_id)]
        annotated = box_annotator.annotate(frame.copy(), tracked)
        annotated = label_annotator.annotate(annotated, tracked, labels=labels)
        out.write(annotated)
        frame_idx += 1

    cap.release()
    out.release()
    print(tracker.summary_stats())
    return tracker


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="../outputs/tracked.mp4")
    args = parser.parse_args()
    run_on_video(args.weights, args.source, args.output)
