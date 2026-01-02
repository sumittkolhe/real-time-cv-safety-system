"""
Base detector class for the Real-Time CV Safety System.
Provides abstract interface for all detection modules.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import cv2


@dataclass
class Detection:
    """
    Data class representing a single detection result.
    
    Attributes:
        class_name: Name of detected class (e.g., 'hardhat', 'fire')
        confidence: Detection confidence score (0-1)
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        category: Safety category ('safe', 'warning', 'danger')
        metadata: Additional detection-specific data
    """
    class_name: str
    confidence: float
    bbox: List[int]
    category: str = 'warning'
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseDetector(ABC):
    """
    Abstract base class for all detection modules.
    
    All detector implementations should inherit from this class
    and implement the required abstract methods.
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize the detector.
        
        Args:
            config: Configuration dictionary for the detector.
        """
        self.config = config or {}
        self.confidence_threshold = self.config.get('confidence_threshold', 0.5)
        self.model = None
        self.is_initialized = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """
        Initialize the detection model.
        
        Returns:
            True if initialization successful, False otherwise.
        """
        pass
    
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Perform detection on a single frame.
        
        Args:
            frame: Input frame as numpy array (BGR format).
            
        Returns:
            List of Detection objects.
        """
        pass
    
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame before detection.
        
        Args:
            frame: Input frame.
            
        Returns:
            Preprocessed frame.
        """
        return frame
    
    def postprocess(self, detections: List[Detection]) -> List[Detection]:
        """
        Postprocess detections (e.g., filtering, NMS).
        
        Args:
            detections: Raw detection results.
            
        Returns:
            Filtered detections.
        """
        # Filter by confidence threshold
        return [d for d in detections if d.confidence >= self.confidence_threshold]
    
    def draw_detections(
        self, 
        frame: np.ndarray, 
        detections: List[Detection],
        colors: dict = None
    ) -> np.ndarray:
        """
        Draw detection results on frame.
        
        Args:
            frame: Input frame to draw on.
            detections: List of detections to visualize.
            colors: Color mapping for categories.
            
        Returns:
            Frame with drawn detections.
        """
        if colors is None:
            colors = {
                'safe': (0, 255, 0),      # Green
                'warning': (0, 165, 255),  # Orange
                'danger': (0, 0, 255)      # Red
            }
        
        output = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            color = colors.get(det.category, (255, 255, 255))
            
            # Draw bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label = f"{det.class_name}: {det.confidence:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                output, 
                (x1, y1 - label_h - 10), 
                (x1 + label_w, y1), 
                color, 
                -1
            )
            
            # Draw label text
            cv2.putText(
                output, 
                label, 
                (x1, y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (255, 255, 255), 
                1
            )
        
        return output
    
    def get_name(self) -> str:
        """Get detector name."""
        return self.__class__.__name__
    
    def cleanup(self):
        """Cleanup resources."""
        self.model = None
        self.is_initialized = False
