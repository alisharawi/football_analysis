# Football Analysis

A computer-vision system that analyses football (soccer) match footage. It detects and tracks players, referees and the ball, works out which team each player belongs to, measures ball possession, compensates for camera movement, and estimates each player's speed and distance covered in real-world units.

![Annotated output frame showing tracked players, team colours, speed and distance, and ball possession](SS.png)

## Features

- **Object detection:** a YOLO model fine-tuned on a football dataset detects players, goalkeepers, referees and the ball.
- **Tracking:** ByteTrack keeps a consistent ID for each object across frames.
- **Team assignment:** K-Means clustering on each player's shirt colour splits players into two teams.
- **Ball interpolation:** fills in frames where the ball wasn't detected.
- **Ball possession:** assigns the ball to the nearest player and shows each team's possession percentage.
- **Camera movement estimation:** optical flow (Lucas-Kanade) measures how the camera pans, so player movement isn't confused with camera movement.
- **Perspective transformation:** maps pixel positions onto real pitch coordinates in metres.
- **Speed and distance:** shows each player's speed (km/h) and total distance covered (m) below them.

## How it works

```
video ─► YOLO detection ─► ByteTrack tracking ─► camera movement correction
      ─► perspective transform (pixels → metres) ─► speed & distance
      ─► team assignment (K-Means) ─► ball possession ─► annotated video
```

## Project structure

```
football_analysis/
├── main.py                         # runs the full pipeline
├── yolo_inference.py               # quick test of the detection model
├── trackers/                       # detection, tracking, ball interpolation, drawing
├── team_assigner/                  # K-Means team colour assignment
├── player_ball_assigner/           # assigns the ball to the closest player
├── camera_movement_estimator/      # optical-flow camera movement
├── view_transformer/               # perspective transform to pitch coordinates
├── speed_and_distance_estimator/   # player speed and distance covered
├── utils/                          # video reading/saving and bbox helpers
├── training/                       # model training script and notebook
└── development_and_analysis/       # notebook for exploring colour assignment
```

## Requirements

- Python 3.10+
- An NVIDIA GPU with CUDA is recommended for training and running detection

Install the dependencies:

```bash
pip install ultralytics supervision==0.18.0 opencv-python numpy pandas scikit-learn
```

`supervision` is pinned because the tracker uses the `ByteTrack` arguments from that version.

## Getting started

1. **Clone the repository**
   ```bash
   git clone https://github.com/alisharawi/football_analysis.git
   cd football_analysis
   ```

2. **Add the model weights.** Trained weights aren't stored in the repo. Train your own (see [Training](#training)) and place the result at `models/best.pt`.

3. **Add an input video.** Put a match clip at `input_videos/08fd33_4.mp4`, or change `video_path` in `main.py`.

4. **Run the pipeline**
   ```bash
   python main.py
   ```
   The annotated video is saved to `output_videos/output_video.avi`.

### Stubs (cached results)

Detection and camera-movement estimation are slow, so their results are cached as pickle files in `stubs/`. `main.py` reads from these when they exist (`read_from_stub=True`). If you change the video, delete the `stubs/` files so they're regenerated.

## Training

The detector is a YOLOv5 (`yolov5xu`) model fine-tuned on the [Football Players Detection dataset](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) from Roboflow Universe.

1. Download the dataset in YOLO format into `training/football-players-detection-1/` (the notebook `training/football_training_yolo_v5.ipynb` shows how, using the Roboflow API).
2. Train:
   ```bash
   python training/train.py
   ```
   Training runs for 100 epochs at 640 px. Results are written to `runs/detect/train/`; copy `weights/best.pt` to `models/best.pt`.

## Limitations

- The pixel corners used for the perspective transform in `view_transformer/view_transformer.py` are set for the sample clip's camera angle. For a different video, update `pixel_verticies` to match four known points on the pitch.
- Speed and distance are only calculated while a player is inside that measured area of the pitch.
- Team assignment assumes the two teams wear clearly different shirt colours.

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Supervision](https://github.com/roboflow/supervision) for ByteTrack
- [Roboflow Universe](https://universe.roboflow.com/) for the dataset
