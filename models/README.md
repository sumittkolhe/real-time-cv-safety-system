# Model Downloads

This directory contains the deep learning models used by the safety detection system.

## Automatic Downloads

When you run the system for the first time, YOLOv8 models will be automatically downloaded from Ultralytics.

## Manual Download (Optional)

For custom-trained models:

### PPE Detection Model
```bash
# Download pre-trained PPE model (optional)
# Place as: models/ppe_yolov8n.pt
```

### Fire Detection Model
```bash
# Download pre-trained fire detection model (optional)
# Place as: models/fire_yolov8n.pt
```

## Model Sizes

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| YOLOv8n | ~6MB | Fastest | Good |
| YOLOv8s | ~22MB | Fast | Better |
| YOLOv8m | ~52MB | Medium | High |
| YOLOv8l | ~87MB | Slower | Highest |

## Note

The system uses YOLOv8n (nano) by default for optimal real-time performance.
Models will be cached in `~/.cache/ultralytics/` after first download.
