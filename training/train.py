"""Train YOLO on the football-players-detection dataset using the GPU.

Run from the project folder with the .venv Python:
    .\.venv\Scripts\python.exe training\train.py
"""
from pathlib import Path

import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA_YAML = HERE / "football-players-detection-1" / "data.yaml"


def main():
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available - run this with .venv\\Scripts\\python.exe")
    print("GPU:", torch.cuda.get_device_name(0))

    model = YOLO("yolov5x.pt")  # Ultralytics will download yolov5xu.pt
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        device=0,
        batch=-1,      # auto batch size for your 8 GB VRAM
        workers=2,     # set to 0 if it hangs at the dataloader on Windows
        project=str(HERE.parent / "runs" / "detect"),
        name="train",
    )


if __name__ == "__main__":  # required on Windows for dataloader workers
    main()
