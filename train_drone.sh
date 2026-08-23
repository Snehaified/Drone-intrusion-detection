#!/bin/bash
# ============================================================
# Slurm Job: Train YOLOv8 Drone/Bird Detector on A100 GPU
# Submit with: sbatch train_drone.sh
# ============================================================
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=08:00:00
#SBATCH --job-name=drone_detector
#SBATCH --output=drone_detector_%j.log
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

echo "============================================================"
echo "  Drone Detector training starting on $(hostname)"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "  Time: $(date)"
echo "============================================================"

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate drone-detection

# Go to project root
cd ~/drone-intrusion-detection

# Train
python src/detect.py train \
  --data data/roboflow_drone_bird/data.yaml \
  --epochs 100 \
  --imgsz 960 \
  --model yolov8s.pt \
  --device auto

echo "============================================================"
echo "  Training finished at $(date)"
echo "  Weights saved to: outputs/drone_bird_detector/weights/"
echo "============================================================"
