# Real-Time Computer Vision Safety System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)](https://opencv.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red.svg)](https://ultralytics.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-ready real-time computer vision system for detecting safety-critical events using deep learning. Built with Python, OpenCV, YOLOv8, and MediaPipe.

![Safety System Demo](https://via.placeholder.com/800x400/1a1a2e/eee?text=Real-Time+Safety+Detection)

## 🎯 Features

- **PPE Detection** - Detect personal protective equipment (hard hats, safety vests, goggles)
- **Fire & Smoke Detection** - Early warning system for fire hazards using color analysis and deep learning
- **Fall Detection** - Real-time human fall detection using pose estimation
- **Multi-Source Support** - Webcam, video files, RTSP/HTTP streams
- **Real-Time Performance** - Optimized for 30+ FPS on standard hardware
- **Alert System** - Configurable notifications with cooldown and history tracking
- **GPU Acceleration** - CUDA support for enhanced performance

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Video Input Sources                       │
│         (Webcam / Video File / RTSP Stream)                 │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                   Video Stream Handler                       │
│            (Threaded capture, buffering)                    │
└─────────────────────┬───────────────────────────────────────┘
                      │
         ┌────────────┼────────────┐
         ▼            ▼            ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│PPE Detector │ │Fire Detector│ │Fall Detector│
│  (YOLOv8)   │ │(Color+YOLO) │ │ (MediaPipe) │
└──────┬──────┘ └──────┬──────┘ └──────┬──────┘
       │               │               │
       └───────────────┼───────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                     Alert System                             │
│         (Cooldown, logging, notifications)                  │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              Real-Time Visualization                         │
│       (Bounding boxes, FPS, status overlay)                 │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
real-time-cv-safety-system/
├── src/
│   ├── __init__.py
│   ├── main.py              # Main application entry point
│   ├── detector.py          # Base detector class
│   ├── ppe_detector.py      # PPE detection module
│   ├── fire_detector.py     # Fire/smoke detection module
│   ├── fall_detector.py     # Fall detection module
│   ├── video_stream.py      # Video stream handler
│   ├── alert_system.py      # Alert/notification system
│   └── utils.py             # Utility functions
├── config/
│   └── config.yaml          # Configuration file
├── models/
│   └── README.md            # Model download instructions
├── tests/
│   └── test_detectors.py    # Unit tests
├── demo/
│   └── demo_safety_system.py # Demo without camera
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Webcam (optional, for live detection)
- NVIDIA GPU (optional, for acceleration)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/sumittkolhe/real-time-cv-safety-system.git
   cd real-time-cv-safety-system
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **For GPU acceleration** (optional)
   ```bash
   # Install PyTorch with CUDA support
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

### Running the System

**Basic usage with webcam:**
```bash
python src/main.py --source webcam
```

**Run specific detectors:**
```bash
python src/main.py --source webcam --detectors ppe fire
```

**Process a video file:**
```bash
python src/main.py --source path/to/video.mp4 --save output.mp4
```

**Demo mode (no camera required):**
```bash
python demo/demo_safety_system.py
```

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

```yaml
model:
  confidence_threshold: 0.5    # Detection confidence (0-1)
  yolo_variant: 'n'            # Model size: n, s, m, l
  use_gpu: true

video:
  frame_width: 640
  frame_height: 480
  frame_skip: 1               # Process every Nth frame

detectors:
  ppe:
    enabled: true
  fire:
    enabled: true
    use_color_detection: true
  fall:
    enabled: true
    fall_sensitivity: 0.4

alerts:
  cooldown_seconds: 5
  log_to_file: true
```

## 📊 Detection Modules

### PPE Detection
Detects personal protective equipment using YOLOv8:
- Hard hats / Safety helmets
- High-visibility safety vests
- Safety goggles
- Work gloves

### Fire Detection
Multi-modal fire and smoke detection:
- Color-based analysis in HSV space
- Deep learning classification
- Configurable sensitivity thresholds

### Fall Detection  
Human fall detection using pose estimation:
- MediaPipe Pose for skeleton tracking
- Motion analysis for sudden vertical changes
- Configurable fall sensitivity

## 🎮 Controls

| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `S` | Save screenshot |
| `P` | Toggle PPE detection (demo) |
| `F` | Toggle fire simulation (demo) |

## 📈 Performance

| Hardware | FPS (640x480) | FPS (1280x720) |
|----------|---------------|----------------|
| CPU only | 8-12 FPS | 4-6 FPS |
| NVIDIA GTX 1060 | 25-30 FPS | 15-20 FPS |
| NVIDIA RTX 3060 | 50+ FPS | 35-40 FPS |

### Optimization Tips
- Use smaller model variants (`yolo_variant: 'n'`)
- Reduce resolution for faster processing
- Enable frame skipping (`frame_skip: 2`)
- Use GPU acceleration when available

## 🧪 Testing

Run unit tests:
```bash
python -m pytest tests/ -v
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection
- [MediaPipe](https://mediapipe.dev/) - Pose estimation
- [OpenCV](https://opencv.org/) - Computer vision library

## 📧 Contact

**Sumit Kolhe**
- GitHub: [@sumittkolhe](https://github.com/sumittkolhe)

---

<p align="center">
  Made with ❤️ for workplace safety
</p>
