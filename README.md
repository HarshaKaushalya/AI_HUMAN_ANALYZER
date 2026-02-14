# AI Human Analyzer

Streamlit app for face + full-body human analysis on videos/webcam frames.

## Features

- Face analysis (existing): face box, emotion, attention, head pose, blinks, age/gender.
- Full-body pose analysis (new): MediaPipe Pose Landmarker with 2D landmarks, optional world coords, pose confidence, body box, joint angles.
- Activity recognition (new): `standing`, `sitting`, `walking`, `running`, `climbing`, `unknown`.
- Temporal smoothing: EMA on angles + short motion history for stable activity labels.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Pose Model (.task)

Place one pose model file in `assets/models/`:

- `pose_landmarker_lite.task` (recommended for CPU)
- or `pose_landmarker_full.task`
- or `pose_landmarker_heavy.task`

PowerShell download example (lite model):

```powershell
New-Item -ItemType Directory -Force assets\models | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" `
  -OutFile "assets/models/pose_landmarker_lite.task"
```

If the file is missing, the app runs in face-only mode and reports the pose status in output.

## Run Streamlit

```powershell
streamlit run app.py
```

## Quick Activity Timeline Test

Use the CLI script to print activity transitions from a sample video:

```powershell
python -m src.pose.quick_test --video path\to\sample.mp4 --pose-interval 2 --analysis-width 512
```

Optional model args:

```powershell
python -m src.pose.quick_test --video path\to\sample.mp4 --model-dir assets/models --model pose_landmarker_lite.task
```

## Performance Tips

- Keep input width moderate (for example 640 in app sidebar).
- Pose inference runs every 2nd frame by default (`pose_interval=2` in `app.py`).
- Keep `pose_landmarker_lite.task` for highest CPU FPS.

## Troubleshooting

- `PoseStatus` says model missing:
  - ensure `.task` file exists in `assets/models/`.
- Low FPS:
  - lower processing width in Streamlit sidebar.
  - increase pose interval (for example `pose_interval=3`) in `app.py`.
- Frequent `unknown` activity:
  - ensure full body (hips/knees/ankles) stays visible in frame.
  - avoid strong motion blur and poor lighting.
