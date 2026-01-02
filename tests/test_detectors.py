"""
Unit tests for detection modules.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.detector import Detection, BaseDetector
from src.utils import calculate_iou, FPSCounter, load_config


class TestDetection:
    """Tests for Detection dataclass."""
    
    def test_detection_creation(self):
        """Test creating a Detection object."""
        det = Detection(
            class_name='test',
            confidence=0.95,
            bbox=[10, 20, 100, 200],
            category='safe'
        )
        
        assert det.class_name == 'test'
        assert det.confidence == 0.95
        assert det.bbox == [10, 20, 100, 200]
        assert det.category == 'safe'
        assert det.metadata == {}
    
    def test_detection_with_metadata(self):
        """Test Detection with metadata."""
        det = Detection(
            class_name='fire',
            confidence=0.8,
            bbox=[0, 0, 50, 50],
            category='danger',
            metadata={'method': 'color'}
        )
        
        assert det.metadata == {'method': 'color'}


class TestUtils:
    """Tests for utility functions."""
    
    def test_calculate_iou_identical(self):
        """Test IoU of identical boxes."""
        box = [0, 0, 100, 100]
        iou = calculate_iou(box, box)
        assert iou == 1.0
    
    def test_calculate_iou_no_overlap(self):
        """Test IoU of non-overlapping boxes."""
        box1 = [0, 0, 50, 50]
        box2 = [100, 100, 150, 150]
        iou = calculate_iou(box1, box2)
        assert iou == 0.0
    
    def test_calculate_iou_partial_overlap(self):
        """Test IoU of partially overlapping boxes."""
        box1 = [0, 0, 100, 100]
        box2 = [50, 50, 150, 150]
        iou = calculate_iou(box1, box2)
        
        # Expected: intersection = 50*50 = 2500
        # Union = 10000 + 10000 - 2500 = 17500
        # IoU = 2500/17500 ≈ 0.143
        assert 0.14 < iou < 0.15
    
    def test_fps_counter(self):
        """Test FPS counter."""
        counter = FPSCounter(avg_frames=5)
        
        # First update returns 0 (no previous frame)
        fps1 = counter.update()
        assert fps1 == 0.0
        
        # Subsequent updates should return positive FPS
        import time
        time.sleep(0.1)
        fps2 = counter.update()
        assert fps2 > 0
    
    def test_load_default_config(self):
        """Test loading default config when file not found."""
        config = load_config('nonexistent_file.yaml')
        
        assert 'model' in config
        assert 'video' in config
        assert 'detectors' in config


class TestBaseDetector:
    """Tests for BaseDetector class."""
    
    def test_draw_detections(self):
        """Test drawing detections on frame."""
        # Create a simple detector for testing
        class SimpleDetector(BaseDetector):
            def initialize(self):
                return True
            
            def detect(self, frame):
                return []
        
        detector = SimpleDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        detections = [
            Detection('test', 0.9, [10, 10, 100, 100], 'safe'),
            Detection('warning', 0.8, [200, 200, 300, 300], 'warning')
        ]
        
        output = detector.draw_detections(frame, detections)
        
        # Check that output is modified
        assert output is not None
        assert output.shape == frame.shape


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
