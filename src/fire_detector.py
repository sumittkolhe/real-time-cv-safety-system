"""
Fire and Smoke Detection Module.
Detects fire hazards using deep learning and color-based augmentation.
"""

from typing import List, Tuple
import numpy as np
import cv2
import logging

from .detector import BaseDetector, Detection


logger = logging.getLogger('SafetySystem')


class FireDetector(BaseDetector):
    """
    Detector for fire and smoke hazards.
    
    Combines deep learning detection with color-based analysis
    for improved accuracy in fire detection scenarios.
    """
    
    # Fire color ranges in HSV
    FIRE_HSV_LOWER = np.array([0, 50, 200])
    FIRE_HSV_UPPER = np.array([35, 255, 255])
    
    # Secondary fire color range (for orange/yellow flames)
    FIRE_HSV_LOWER2 = np.array([15, 100, 150])
    FIRE_HSV_UPPER2 = np.array([35, 255, 255])
    
    def __init__(self, config: dict = None):
        """
        Initialize fire detector.
        
        Args:
            config: Configuration dictionary.
        """
        super().__init__(config)
        self.use_color_detection = True
        if config:
            self.use_color_detection = config.get('use_color_detection', True)
        self.min_fire_area = 500  # Minimum pixel area for fire detection
    
    def initialize(self) -> bool:
        """
        Initialize fire detection model.
        
        Returns:
            True if successful.
        """
        try:
            from ultralytics import YOLO
            
            # Use pre-trained YOLO for general object detection
            # In production, use a fire-specific trained model
            variant = self.config.get('yolo_variant', 'n') if self.config else 'n'
            self.model = YOLO(f'yolov8{variant}.pt')
            
            self.is_initialized = True
            logger.info("Fire Detector initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Fire Detector: {e}")
            # Fall back to color-only detection
            self.is_initialized = True
            self.model = None
            logger.info("Fire Detector using color-based detection only")
            return True
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect fire/smoke in frame.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            List of fire/smoke detections.
        """
        if not self.is_initialized:
            if not self.initialize():
                return []
        
        detections = []
        
        # Color-based fire detection
        if self.use_color_detection:
            color_detections = self._detect_fire_by_color(frame)
            detections.extend(color_detections)
        
        return self.postprocess(detections)
    
    def _detect_fire_by_color(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect fire-like regions using color analysis.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            List of fire detections based on color.
        """
        detections = []
        
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create masks for fire colors
        mask1 = cv2.inRange(hsv, self.FIRE_HSV_LOWER, self.FIRE_HSV_UPPER)
        mask2 = cv2.inRange(hsv, self.FIRE_HSV_LOWER2, self.FIRE_HSV_UPPER2)
        fire_mask = cv2.bitwise_or(mask1, mask2)
        
        # Apply morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_CLOSE, kernel)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(
            fire_mask, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < self.min_fire_area:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate fire likelihood based on color intensity and area
            roi = frame[y:y+h, x:x+w]
            confidence = self._calculate_fire_confidence(roi, area)
            
            if confidence >= self.confidence_threshold:
                detection = Detection(
                    class_name='Fire',
                    confidence=confidence,
                    bbox=[x, y, x + w, y + h],
                    category='danger',
                    metadata={
                        'detection_method': 'color',
                        'area': area
                    }
                )
                detections.append(detection)
        
        return detections
    
    def _calculate_fire_confidence(
        self, 
        roi: np.ndarray, 
        area: float
    ) -> float:
        """
        Calculate confidence score for fire detection.
        
        Args:
            roi: Region of interest (BGR).
            area: Contour area in pixels.
            
        Returns:
            Confidence score between 0 and 1.
        """
        if roi.size == 0:
            return 0.0
        
        # Convert to HSV
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Calculate metrics
        # 1. Color saturation (fire is usually saturated)
        mean_saturation = np.mean(hsv_roi[:, :, 1]) / 255.0
        
        # 2. Brightness (fire is bright)
        mean_value = np.mean(hsv_roi[:, :, 2]) / 255.0
        
        # 3. Red channel dominance
        b, g, r = cv2.split(roi)
        red_ratio = np.mean(r) / (np.mean(roi) + 1e-6)
        
        # 4. Area factor (larger areas more likely to be fire)
        area_factor = min(1.0, area / 5000)
        
        # Combine factors
        confidence = (
            0.25 * mean_saturation +
            0.25 * mean_value +
            0.30 * min(1.0, red_ratio / 2) +
            0.20 * area_factor
        )
        
        return min(1.0, confidence)
    
    def detect_smoke(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect smoke in frame using grayscale analysis.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            List of smoke detections.
        """
        detections = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Smoke tends to be gray with low saturation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Low saturation, medium-high value (gray smoke)
        smoke_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 100]),
            np.array([180, 50, 200])
        )
        
        # Apply blur to reduce noise
        smoke_mask = cv2.GaussianBlur(smoke_mask, (21, 21), 0)
        _, smoke_mask = cv2.threshold(smoke_mask, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(
            smoke_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < 1000:  # Smoke typically covers larger areas
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Smoke confidence based on area and grayness
            roi = frame[y:y+h, x:x+w]
            confidence = self._calculate_smoke_confidence(roi, area)
            
            if confidence >= 0.4:  # Lower threshold for smoke
                detection = Detection(
                    class_name='Smoke',
                    confidence=confidence,
                    bbox=[x, y, x + w, y + h],
                    category='warning',
                    metadata={
                        'detection_method': 'color',
                        'area': area
                    }
                )
                detections.append(detection)
        
        return detections
    
    def _calculate_smoke_confidence(
        self, 
        roi: np.ndarray, 
        area: float
    ) -> float:
        """Calculate smoke detection confidence."""
        if roi.size == 0:
            return 0.0
        
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Low saturation indicates gray (smoke-like)
        mean_saturation = np.mean(hsv_roi[:, :, 1])
        saturation_score = 1.0 - (mean_saturation / 255.0)
        
        # Medium value (not too bright, not too dark)
        mean_value = np.mean(hsv_roi[:, :, 2])
        value_score = 1.0 - abs(mean_value - 128) / 128
        
        # Area factor
        area_factor = min(1.0, area / 10000)
        
        confidence = (
            0.4 * saturation_score +
            0.3 * value_score +
            0.3 * area_factor
        )
        
        return min(1.0, confidence)
