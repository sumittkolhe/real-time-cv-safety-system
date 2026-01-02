"""
PPE (Personal Protective Equipment) Detection Module.
Detects presence/absence of safety equipment like hard hats, vests, goggles.
"""

from typing import List
import numpy as np
import cv2
import logging

from .detector import BaseDetector, Detection


logger = logging.getLogger('SafetySystem')


class PPEDetector(BaseDetector):
    """
    Detector for Personal Protective Equipment.
    
    Uses YOLOv8 to detect persons and safety equipment,
    then analyzes compliance based on detected items.
    """
    
    # COCO class indices for relevant objects
    PERSON_CLASS = 0
    
    # PPE-related classes (custom model or mapped from COCO)
    PPE_CLASSES = {
        'hardhat': {'required': True, 'category': 'danger'},
        'safety_vest': {'required': True, 'category': 'warning'},
        'goggles': {'required': False, 'category': 'warning'},
        'person': {'required': False, 'category': 'safe'}
    }
    
    def __init__(self, config: dict = None):
        """
        Initialize PPE detector.
        
        Args:
            config: Configuration dictionary.
        """
        super().__init__(config)
        self.model_path = config.get('model_path', None) if config else None
        self.detect_classes = config.get('detect_classes', ['person']) if config else ['person']
    
    def initialize(self) -> bool:
        """
        Initialize the YOLOv8 model for PPE detection.
        
        Returns:
            True if successful.
        """
        try:
            from ultralytics import YOLO
            
            # Use custom PPE model if available, otherwise use COCO model
            if self.model_path:
                self.model = YOLO(self.model_path)
            else:
                # Use pre-trained YOLOv8n for person detection
                variant = self.config.get('yolo_variant', 'n')
                self.model = YOLO(f'yolov8{variant}.pt')
            
            self.is_initialized = True
            logger.info("PPE Detector initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize PPE Detector: {e}")
            return False
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect PPE compliance in frame.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            List of detections with PPE status.
        """
        if not self.is_initialized:
            if not self.initialize():
                return []
        
        detections = []
        
        try:
            # Run YOLO inference
            results = self.model(frame, verbose=False)
            
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                
                for i, box in enumerate(boxes):
                    # Get detection info
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = self.model.names[cls_id]
                    
                    # Filter by confidence
                    if conf < self.confidence_threshold:
                        continue
                    
                    # Get bounding box
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    
                    # Determine category based on detection
                    if cls_name == 'person':
                        # Person detected - check for PPE
                        # In a real system, you'd check for PPE around/on the person
                        category = 'warning'  # Warning until PPE confirmed
                        detection_name = 'Person (PPE Check)'
                    else:
                        # PPE item detected
                        ppe_info = self.PPE_CLASSES.get(cls_name.lower(), {})
                        category = ppe_info.get('category', 'safe')
                        detection_name = cls_name
                    
                    detection = Detection(
                        class_name=detection_name,
                        confidence=conf,
                        bbox=[int(x1), int(y1), int(x2), int(y2)],
                        category=category,
                        metadata={'original_class': cls_name}
                    )
                    detections.append(detection)
            
        except Exception as e:
            logger.error(f"PPE detection error: {e}")
        
        return self.postprocess(detections)
    
    def analyze_compliance(
        self, 
        person_box: List[int], 
        ppe_detections: List[Detection]
    ) -> dict:
        """
        Analyze PPE compliance for a detected person.
        
        Args:
            person_box: Person bounding box [x1, y1, x2, y2]
            ppe_detections: List of PPE detections
            
        Returns:
            Compliance analysis dictionary.
        """
        from .utils import calculate_iou
        
        compliance = {
            'has_hardhat': False,
            'has_vest': False,
            'has_goggles': False,
            'is_compliant': False
        }
        
        for det in ppe_detections:
            # Check if PPE is near/overlapping with person
            iou = calculate_iou(person_box, det.bbox)
            
            if iou > 0.1:  # Some overlap
                cls_lower = det.class_name.lower()
                if 'hardhat' in cls_lower or 'helmet' in cls_lower:
                    compliance['has_hardhat'] = True
                elif 'vest' in cls_lower:
                    compliance['has_vest'] = True
                elif 'goggles' in cls_lower or 'glasses' in cls_lower:
                    compliance['has_goggles'] = True
        
        # Check overall compliance (hardhat and vest required)
        compliance['is_compliant'] = (
            compliance['has_hardhat'] and compliance['has_vest']
        )
        
        return compliance
