"""
Stage 1: Detection
Fine-tunes YOLO for 3-class detection: drone / bird / aircraft.

The core contribution here is NOT "using YOLO" — it's explicitly handling
the drone-vs-bird confusion problem, which is the real failure mode of
naive counter-drone detection systems (most false alarms come from birds
at distance, not from missing drones entirely).

Usage:
    python detect.py train --data ../data/roboflow_drone_bird/data.yaml
    python detect.py infer --weights ../models/best.pt --source path/to/video.mp4
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch

def get_device(preferred: str = "auto") -> str:
    """Confirm GPU availability instead of silently falling back to CPU."""
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        device = "0"
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("WARNING: No GPU detected — training will run on CPU and will be slow.")
    return device

def train(data_yaml: str, epochs: int = 100, imgsz: int = 960, model_size: str = "yolov8s.pt", device: str = "auto"):
    """
    Fine-tune YOLO on the drone/bird(/aircraft) dataset.

    imgsz=960 (higher than the YOLO default of 640) matters here: drones are
    often small objects (<32px), and detection accuracy on small objects is
    very sensitive to input resolution. This is worth calling out explicitly
    in your write-up as a deliberate choice, not a default.
    """
    model = YOLO(model_size)
    device = get_device(device)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        patience=20,
        project="../outputs",
        name="drone_bird_detector",
        # Small-object-friendly augmentation settings
        mosaic=1.0,
        scale=0.5,
        copy_paste=0.3,  # helps with rare/small object classes
    )
    print(f"Training complete. Best weights: {results.save_dir}/weights/best.pt")
    return results


def evaluate(weights: str, data_yaml: str):
    """Run validation and print per-class metrics (crucial: check drone vs
    bird confusion specifically, not just overall mAP)."""
    model = YOLO(weights)
    metrics = model.val(data=data_yaml, imgsz=960)
    print("\n=== Per-class mAP50-95 ===")
    for i, name in enumerate(metrics.names.values()):
        print(f"{name}: {metrics.box.maps[i]:.3f}")
    print(f"\nOverall mAP50: {metrics.box.map50:.3f}")
    print(f"Overall mAP50-95: {metrics.box.map:.3f}")
    return metrics


def infer(weights: str, source: str, conf: float = 0.25, save: bool = True):
    """Run inference on an image, video, or directory."""
    model = YOLO(weights)
    results = model.predict(
        source=source,
        conf=conf,
        imgsz=960,
        save=save,
        project="../outputs",
        name="inference",
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data", required=True, help="path to data.yaml")
    p_train.add_argument("--epochs", type=int, default=100)
    p_train.add_argument("--imgsz", type=int, default=960)
    p_train.add_argument("--model", default="yolov8s.pt")
    p_train.add_argument("--device", default="auto", help="'0' for GPU, 'cpu' for CPU, 'auto' to detect")

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--weights", required=True)
    p_eval.add_argument("--data", required=True)

    p_infer = sub.add_parser("infer")
    p_infer.add_argument("--weights", required=True)
    p_infer.add_argument("--source", required=True)
    p_infer.add_argument("--conf", type=float, default=0.25)
    
    args = parser.parse_args()

    if args.command == "train":
        train(args.data, args.epochs, args.imgsz, args.model, args.device)
    elif args.command == "eval":
        evaluate(args.weights, args.data)
    elif args.command == "infer":
        infer(args.weights, args.source, args.conf)
