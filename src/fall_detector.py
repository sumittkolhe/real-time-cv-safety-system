"""
Fall Detection Module.
Detects human falls using pose estimation and motion analysis.
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2
import logging
from collections import deque

from .detector import BaseDetector, Detection


logger = logging.getLogger('SafetySystem')


class FallDetector(BaseDetector):
    """
    Detector for human falls using pose estimation.
    
    Uses MediaPipe Pose to track body landmarks and detect
    sudden changes in posture indicating a fall.
    """
    
    # Key pose landmarks for fall detection
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    
    def __init__(self, config: dict = None):
        """
        Initialize fall detector.
        
        Args:
            config: Configuration dictionary.
        """
        super().__init__(config)
        self.pose = None
        self.pose_threshold = 0.5
        self.fall_sensitivity = 0.4
        
        if config:
            self.pose_threshold = config.get('pose_threshold', 0.5)
            self.fall_sensitivity = config.get('fall_sensitivity', 0.4)
        
        # Track pose history for motion analysis
        self.pose_history = deque(maxlen=15)
        self.fall_cooldown = 0
        self.cooldown_frames = 30
    
    def initialize(self) -> bool:
        """
        Initialize MediaPipe Pose.
        
        Returns:
            True if successful.
        """
        try:
            import mediapipe as mp
            
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            self.is_initialized = True
            logger.info("Fall Detector initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Fall Detector: {e}")
            return False
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect falls in frame.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            List of fall detections.
        """
        if not self.is_initialized:
            if not self.initialize():
                return []
        
        detections = []
        
        # Decrement cooldown
        if self.fall_cooldown > 0:
            self.fall_cooldown -= 1
        
        try:
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                # Get key points
                pose_data = self._extract_pose_data(landmarks, frame.shape)
                
                # Add to history
                self.pose_history.append(pose_data)
                
                # Check for fall
                is_fall, confidence = self._detect_fall(pose_data)
                
                if is_fall and self.fall_cooldown == 0:
                    # Get bounding box from pose
                    bbox = self._get_pose_bbox(landmarks, frame.shape)
                    
                    detection = Detection(
                        class_name='FALL DETECTED',
                        confidence=confidence,
                        bbox=bbox,
                        category='danger',
                        metadata={
                            'pose_data': pose_data,
                            'detection_method': 'pose_estimation'
                        }
                    )
                    detections.append(detection)
                    
                    # Set cooldown to avoid duplicate alerts
                    self.fall_cooldown = self.cooldown_frames
                
                elif not is_fall:
                    # Normal standing/walking pose
                    bbox = self._get_pose_bbox(landmarks, frame.shape)
                    
                    detection = Detection(
                        class_name='Person',
                        confidence=self._get_pose_confidence(landmarks),
                        bbox=bbox,
                        category='safe',
                        metadata={'pose_data': pose_data}
                    )
                    detections.append(detection)
        
        except Exception as e:
            logger.error(f"Fall detection error: {e}")
        
        return detections
    
    def _extract_pose_data(
        self, 
        landmarks, 
        frame_shape: Tuple[int, int, int]
    ) -> dict:
        """
        Extract relevant pose data from landmarks.
        
        Args:
            landmarks: MediaPipe pose landmarks.
            frame_shape: Frame dimensions (h, w, c).
            
        Returns:
            Dictionary with pose metrics.
        """
        h, w = frame_shape[:2]
        
        def get_point(idx):
            lm = landmarks[idx]
            return (lm.x * w, lm.y * h, lm.visibility)
        
        # Get key points
        nose = get_point(self.NOSE)
        left_shoulder = get_point(self.LEFT_SHOULDER)
        right_shoulder = get_point(self.RIGHT_SHOULDER)
        left_hip = get_point(self.LEFT_HIP)
        right_hip = get_point(self.RIGHT_HIP)
        left_ankle = get_point(self.LEFT_ANKLE)
        right_ankle = get_point(self.RIGHT_ANKLE)
        
        # Calculate center points
        shoulder_center = (
            (left_shoulder[0] + right_shoulder[0]) / 2,
            (left_shoulder[1] + right_shoulder[1]) / 2
        )
        hip_center = (
            (left_hip[0] + right_hip[0]) / 2,
            (left_hip[1] + right_hip[1]) / 2
        )
        ankle_center = (
            (left_ankle[0] + right_ankle[0]) / 2,
            (left_ankle[1] + right_ankle[1]) / 2
        )
        
        # Calculate body angle (vertical alignment)
        body_vector = (
            hip_center[0] - shoulder_center[0],
            hip_center[1] - shoulder_center[1]
        )
        body_angle = np.degrees(np.arctan2(body_vector[0], body_vector[1]))
        
        # Calculate height ratio (shoulder to ankle distance)
        body_height = ankle_center[1] - shoulder_center[1]
        body_width = abs(left_shoulder[0] - right_shoulder[0])
        
        # Aspect ratio (height/width) - falls have lower ratio
        aspect_ratio = body_height / (body_width + 1e-6)
        
        return {
            'nose_y': nose[1],
            'shoulder_center': shoulder_center,
            'hip_center': hip_center,
            'ankle_center': ankle_center,
            'body_angle': body_angle,
            'body_height': body_height,
            'aspect_ratio': aspect_ratio,
            'timestamp': cv2.getTickCount()
        }
    
    def _detect_fall(self, pose_data: dict) -> Tuple[bool, float]:
        """
        Detect fall based on pose data and history.
        
        Args:
            pose_data: Current pose data.
            
        Returns:
            Tuple of (is_fall, confidence).
        """
        confidence = 0.0
        
        # Check 1: Body angle (horizontal = fall)
        angle = abs(pose_data['body_angle'])
        if angle > 60:  # Nearly horizontal
            confidence += 0.4
        elif angle > 45:
            confidence += 0.2
        
        # Check 2: Aspect ratio (low ratio = horizontal body)
        aspect_ratio = pose_data['aspect_ratio']
        if aspect_ratio < 1.0:  # Body is wider than tall
            confidence += 0.3
        elif aspect_ratio < 1.5:
            confidence += 0.15
        
        # Check 3: Rapid vertical change (using history)
        if len(self.pose_history) >= 5:
            old_pose = self.pose_history[-5]
            vertical_change = (
                pose_data['shoulder_center'][1] - old_pose['shoulder_center'][1]
            )
            
            # Normalize by body height
            normalized_change = vertical_change / (pose_data['body_height'] + 1e-6)
            
            if normalized_change > self.fall_sensitivity:
                confidence += 0.3
        
        # Determine if fall detected
        is_fall = confidence >= 0.5
        
        return is_fall, min(1.0, confidence)
    
    def _get_pose_bbox(
        self, 
        landmarks, 
        frame_shape: Tuple[int, int, int]
    ) -> List[int]:
        """
        Calculate bounding box from pose landmarks.
        
        Args:
            landmarks: MediaPipe pose landmarks.
            frame_shape: Frame dimensions.
            
        Returns:
            Bounding box [x1, y1, x2, y2].
        """
        h, w = frame_shape[:2]
        
        x_coords = []
        y_coords = []
        
        for lm in landmarks:
            if lm.visibility > 0.5:
                x_coords.append(lm.x * w)
                y_coords.append(lm.y * h)
        
        if not x_coords:
            return [0, 0, w, h]
        
        padding = 20
        x1 = max(0, int(min(x_coords)) - padding)
        y1 = max(0, int(min(y_coords)) - padding)
        x2 = min(w, int(max(x_coords)) + padding)
        y2 = min(h, int(max(y_coords)) + padding)
        
        return [x1, y1, x2, y2]
    
    def _get_pose_confidence(self, landmarks) -> float:
        """Calculate average pose detection confidence."""
        visibilities = [lm.visibility for lm in landmarks]
        return sum(visibilities) / len(visibilities)
    
    def draw_pose(
        self, 
        frame: np.ndarray, 
        results,
        is_fall: bool = False
    ) -> np.ndarray:
        """
        Draw pose skeleton on frame.
        
        Args:
            frame: Input frame.
            results: MediaPipe pose results.
            is_fall: Whether a fall is detected.
            
        Returns:
            Frame with drawn pose.
        """
        output = frame.copy()
        
        if results.pose_landmarks:
            # Choose color based on fall status
            color = (0, 0, 255) if is_fall else (0, 255, 0)
            
            self.mp_drawing.draw_landmarks(
                output,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=color, thickness=2)
            )
        
        return output
    
    def cleanup(self):
        """Cleanup resources."""
        if self.pose:
            self.pose.close()
        super().cleanup()
