"""
Demo script for the Real-Time CV Safety System.
Demonstrates capabilities without requiring a webcam or video file.
"""

import sys
import time
from pathlib import Path
import numpy as np
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging, FPSCounter
from src.detector import Detection


def create_demo_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a demo frame with simulated scene."""
    # Create gradient background
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Industrial/warehouse background
    for i in range(height):
        shade = int(30 + (i / height) * 20)
        frame[i, :] = [shade, shade, shade + 10]
    
    return frame


def draw_simulated_person(frame: np.ndarray, x: int, y: int, has_ppe: bool = True):
    """Draw a simulated person on frame."""
    # Body
    cv2.ellipse(frame, (x, y + 60), (25, 40), 0, 0, 360, (100, 100, 120), -1)
    
    # Head
    cv2.circle(frame, (x, y), 20, (180, 160, 150), -1)
    
    # Hard hat (if has PPE)
    if has_ppe:
        cv2.ellipse(frame, (x, y - 10), (25, 15), 0, 180, 360, (0, 200, 255), -1)
        # Safety vest
        cv2.rectangle(frame, (x - 20, y + 25), (x + 20, y + 80), (0, 165, 255), -1)


def draw_simulated_fire(frame: np.ndarray, x: int, y: int, size: int = 50):
    """Draw simulated fire on frame."""
    # Fire colors
    colors = [
        (0, 0, 255),      # Red
        (0, 128, 255),    # Orange
        (0, 200, 255),    # Yellow
    ]
    
    for i, color in enumerate(colors):
        offset = i * (size // 6)
        pts = np.array([
            [x, y - size + offset],
            [x - size // 2 + offset, y],
            [x + size // 2 - offset, y]
        ], np.int32)
        cv2.fillPoly(frame, [pts], color)


def run_demo():
    """Run the demo simulation."""
    logger = setup_logging()
    fps_counter = FPSCounter()
    
    print("\n" + "=" * 60)
    print("   SAFETY SYSTEM DEMO")
    print("   Simulated Detection Visualization")
    print("=" * 60)
    print("\nThis demo shows simulated safety detections.")
    print("Press 'q' to quit, 'p' to toggle PPE, 'f' to toggle fire.\n")
    
    # Demo state
    show_ppe_violation = False
    show_fire = False
    frame_count = 0
    
    while True:
        # Create demo frame
        frame = create_demo_frame()
        
        # Animate based on frame count
        animation_offset = int(10 * np.sin(frame_count / 20))
        
        # Draw person with/without PPE
        person_x = 200 + animation_offset
        person_y = 200
        draw_simulated_person(frame, person_x, person_y, has_ppe=not show_ppe_violation)
        
        # Draw second person
        draw_simulated_person(frame, 450, 220, has_ppe=True)
        
        # Draw fire if enabled
        if show_fire:
            fire_x = 500 + int(5 * np.sin(frame_count / 5))
            draw_simulated_fire(frame, fire_x, 350, size=60)
        
        # Simulate detections
        detections = []
        
        # Person detections
        detections.append(Detection(
            class_name='Person' if not show_ppe_violation else 'PPE Violation',
            confidence=0.92,
            bbox=[person_x - 40, person_y - 30, person_x + 40, person_y + 100],
            category='safe' if not show_ppe_violation else 'warning'
        ))
        
        detections.append(Detection(
            class_name='Person (PPE OK)',
            confidence=0.88,
            bbox=[410, 190, 490, 340],
            category='safe'
        ))
        
        # Fire detection
        if show_fire:
            detections.append(Detection(
                class_name='FIRE DETECTED',
                confidence=0.95,
                bbox=[440, 290, 560, 380],
                category='danger'
            ))
        
        # Draw detections
        colors = {
            'safe': (0, 255, 0),
            'warning': (0, 165, 255),
            'danger': (0, 0, 255)
        }
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = colors.get(det.category, (255, 255, 255))
            thickness = 3 if det.category == 'danger' else 2
            
            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Label
            label = f"{det.class_name}: {det.confidence:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - lh - 8), (x1 + lw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw UI
        fps = fps_counter.update()
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        cv2.putText(frame, "DEMO MODE", (520, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        
        # Instructions
        cv2.putText(frame, "Press: [P] Toggle PPE | [F] Toggle Fire | [Q] Quit",
                   (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Status indicators
        y_status = 60
        for name, active in [('PPE Detection', True), ('Fire Detection', True), ('Fall Detection', True)]:
            color = (0, 255, 0)
            cv2.putText(frame, f"● {name}", (10, y_status),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_status += 25
        
        # Alert panel
        if show_ppe_violation or show_fire:
            alert_y = 160
            cv2.rectangle(frame, (5, alert_y - 20), (200, alert_y + 50), (0, 0, 80), -1)
            cv2.rectangle(frame, (5, alert_y - 20), (200, alert_y + 50), (0, 0, 255), 2)
            cv2.putText(frame, "ALERTS:", (10, alert_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            if show_ppe_violation:
                cv2.putText(frame, "! PPE Violation", (10, alert_y + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
            if show_fire:
                cv2.putText(frame, "! Fire Hazard", (10, alert_y + 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Display
        cv2.imshow('Safety System Demo', frame)
        
        # Handle input
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('p'):
            show_ppe_violation = not show_ppe_violation
            print(f"PPE Violation: {'ON' if show_ppe_violation else 'OFF'}")
        elif key == ord('f'):
            show_fire = not show_fire
            print(f"Fire Simulation: {'ON' if show_fire else 'OFF'}")
        
        frame_count += 1
    
    cv2.destroyAllWindows()
    print("\nDemo ended.")


if __name__ == '__main__':
    run_demo()
