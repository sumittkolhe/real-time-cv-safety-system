"""
Utility functions for the Real-Time CV Safety System.
"""

import os
import yaml
import logging
from datetime import datetime
from pathlib import Path


def load_config(config_path: str = None) -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, uses default.
        
    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        # Default config path
        config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        logging.warning(f"Config file not found at {config_path}, using defaults")
        return get_default_config()


def get_default_config() -> dict:
    """Return default configuration."""
    return {
        'model': {
            'confidence_threshold': 0.5,
            'nms_threshold': 0.45,
            'yolo_variant': 'n',
            'use_gpu': True
        },
        'video': {
            'frame_width': 640,
            'frame_height': 480,
            'frame_skip': 1,
            'buffer_size': 10
        },
        'detectors': {
            'ppe': {'enabled': True},
            'fire': {'enabled': True},
            'fall': {'enabled': True}
        },
        'display': {
            'show_fps': True,
            'show_boxes': True,
            'show_skeleton': True,
            'colors': {
                'safe': [0, 255, 0],
                'warning': [0, 165, 255],
                'danger': [0, 0, 255]
            }
        }
    }


def setup_logging(log_level: str = 'INFO', log_file: str = None) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file path for logging
        
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger('SafetySystem')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


def calculate_iou(box1: list, box2: list) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: [x1, y1, x2, y2] coordinates
        box2: [x1, y1, x2, y2] coordinates
        
    Returns:
        IoU value between 0 and 1.
    """
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    inter_width = max(0, x2_inter - x1_inter)
    inter_height = max(0, y2_inter - y1_inter)
    inter_area = inter_width * inter_height
    
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def format_fps(fps: float) -> str:
    """Format FPS for display."""
    return f"FPS: {fps:.1f}"


def get_timestamp() -> str:
    """Get formatted timestamp for logging."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path: str) -> Path:
    """Ensure directory exists, create if necessary."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device() -> str:
    """
    Get the best available device for inference.
    
    Returns:
        'cuda' if GPU available, else 'cpu'
    """
    try:
        import torch
        if torch.cuda.is_available():
            return 'cuda'
    except ImportError:
        pass
    return 'cpu'


class FPSCounter:
    """Simple FPS counter for performance monitoring."""
    
    def __init__(self, avg_frames: int = 30):
        """
        Initialize FPS counter.
        
        Args:
            avg_frames: Number of frames to average over.
        """
        self.avg_frames = avg_frames
        self.frame_times = []
        self.last_time = None
    
    def update(self) -> float:
        """
        Update FPS counter with new frame.
        
        Returns:
            Current average FPS.
        """
        import time
        current_time = time.time()
        
        if self.last_time is not None:
            frame_time = current_time - self.last_time
            self.frame_times.append(frame_time)
            
            # Keep only recent frames
            if len(self.frame_times) > self.avg_frames:
                self.frame_times.pop(0)
        
        self.last_time = current_time
        return self.get_fps()
    
    def get_fps(self) -> float:
        """Get current average FPS."""
        if not self.frame_times:
            return 0.0
        avg_time = sum(self.frame_times) / len(self.frame_times)
        return 1.0 / avg_time if avg_time > 0 else 0.0
