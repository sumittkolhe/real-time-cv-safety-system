"""
Real-Time Computer Vision Safety System
Main application entry point.

This system detects safety-critical events using live video streams:
- PPE (Personal Protective Equipment) violations
- Fire and smoke detection
- Fall detection

Usage:
    python main.py --source webcam --detectors all
    python main.py --source video.mp4 --detectors ppe fire
    python main.py --help
"""

import argparse
import sys
import time
from pathlib import Path
import cv2
import logging

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, setup_logging, FPSCounter, get_device
from src.video_stream import VideoStream
from src.detector import Detection
from src.ppe_detector import PPEDetector
from src.fire_detector import FireDetector
from src.fall_detector import FallDetector
from src.alert_system import AlertSystem


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Real-Time Computer Vision Safety System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --source webcam
  python main.py --source 0 --detectors ppe fall
  python main.py --source video.mp4 --detectors all --save output.mp4
        """
    )
    
    parser.add_argument(
        '--source', '-s',
        default='webcam',
        help='Video source: webcam, camera index (0,1,...), video file path, or RTSP URL'
    )
    
    parser.add_argument(
        '--detectors', '-d',
        nargs='+',
        default=['all'],
        choices=['all', 'ppe', 'fire', 'fall'],
        help='Detectors to enable (default: all)'
    )
    
    parser.add_argument(
        '--config', '-c',
        default=None,
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--save', '-o',
        default=None,
        help='Save output video to file'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Run without display window (headless mode)'
    )
    
    parser.add_argument(
        '--confidence', '-t',
        type=float,
        default=0.5,
        help='Detection confidence threshold (default: 0.5)'
    )
    
    parser.add_argument(
        '--resolution',
        type=str,
        default='640x480',
        help='Video resolution WxH (default: 640x480)'
    )
    
    return parser.parse_args()


class SafetySystem:
    """
    Main safety detection system.
    
    Orchestrates multiple detectors and provides real-time
    visualization and alerting.
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize safety system.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.logger = logging.getLogger('SafetySystem')
        
        # Initialize components
        self.detectors = {}
        self.video_stream = None
        self.alert_system = None
        self.fps_counter = FPSCounter()
        
        # Display colors
        self.colors = {
            'safe': (0, 255, 0),      # Green
            'warning': (0, 165, 255),  # Orange
            'danger': (0, 0, 255)      # Red
        }
        
        # Device info
        self.device = get_device()
        self.logger.info(f"Using device: {self.device}")
    
    def initialize_detectors(self, detector_names: list) -> bool:
        """
        Initialize specified detectors.
        
        Args:
            detector_names: List of detector names to initialize.
            
        Returns:
            True if at least one detector initialized successfully.
        """
        if 'all' in detector_names:
            detector_names = ['ppe', 'fire', 'fall']
        
        detector_config = {
            'confidence_threshold': self.config.get('model', {}).get('confidence_threshold', 0.5),
            'yolo_variant': self.config.get('model', {}).get('yolo_variant', 'n')
        }
        
        detector_classes = {
            'ppe': PPEDetector,
            'fire': FireDetector,
            'fall': FallDetector
        }
        
        success_count = 0
        
        for name in detector_names:
            if name in detector_classes:
                try:
                    self.logger.info(f"Initializing {name} detector...")
                    detector = detector_classes[name](detector_config)
                    
                    if detector.initialize():
                        self.detectors[name] = detector
                        success_count += 1
                        self.logger.info(f"✓ {name} detector initialized")
                    else:
                        self.logger.warning(f"✗ Failed to initialize {name} detector")
                        
                except Exception as e:
                    self.logger.error(f"Error initializing {name} detector: {e}")
        
        return success_count > 0
    
    def process_frame(self, frame) -> tuple:
        """
        Process a single frame through all detectors.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            Tuple of (processed_frame, all_detections).
        """
        all_detections = []
        output_frame = frame.copy()
        
        # Run each detector
        for name, detector in self.detectors.items():
            try:
                detections = detector.detect(frame)
                all_detections.extend(detections)
                
                # Trigger alerts for dangerous detections
                for det in detections:
                    if det.category in ['warning', 'danger']:
                        if self.alert_system:
                            self.alert_system.trigger(det)
                
            except Exception as e:
                self.logger.error(f"Error in {name} detector: {e}")
        
        # Draw all detections
        output_frame = self._draw_detections(output_frame, all_detections)
        
        # Draw FPS
        fps = self.fps_counter.update()
        cv2.putText(
            output_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )
        
        # Draw detector status
        y_offset = 60
        for name, detector in self.detectors.items():
            status = "● Active" if detector.is_initialized else "○ Inactive"
            cv2.putText(
                output_frame,
                f"{name.upper()}: {status}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0) if detector.is_initialized else (128, 128, 128),
                1
            )
            y_offset += 25
        
        return output_frame, all_detections
    
    def _draw_detections(self, frame, detections: list):
        """Draw all detections on frame."""
        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            color = self.colors.get(det.category, (255, 255, 255))
            
            # Draw bounding box
            thickness = 3 if det.category == 'danger' else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label = f"{det.class_name}: {det.confidence:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Label background
            cv2.rectangle(
                frame,
                (x1, y1 - label_h - 10),
                (x1 + label_w + 5, y1),
                color,
                -1
            )
            
            # Label text
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return frame
    
    def run(
        self,
        source,
        resolution: tuple = (640, 480),
        save_path: str = None,
        display: bool = True
    ):
        """
        Run the safety system on video source.
        
        Args:
            source: Video source.
            resolution: Frame resolution (width, height).
            save_path: Optional output video path.
            display: Whether to show display window.
        """
        # Initialize video stream
        self.video_stream = VideoStream(
            source=source,
            frame_width=resolution[0],
            frame_height=resolution[1]
        )
        
        if not self.video_stream.start():
            self.logger.error("Failed to start video stream")
            return
        
        # Initialize alert system
        self.alert_system = AlertSystem(
            log_file='logs/alerts.log',
            cooldown_seconds=5.0
        )
        
        # Initialize video writer if saving
        video_writer = None
        if save_path:
            from src.video_stream import VideoWriter
            video_writer = VideoWriter(
                save_path,
                fps=self.video_stream.fps,
                frame_size=resolution
            )
            video_writer.open()
        
        self.logger.info("=" * 50)
        self.logger.info("Real-Time CV Safety System Running")
        self.logger.info(f"Source: {source}")
        self.logger.info(f"Resolution: {resolution[0]}x{resolution[1]}")
        self.logger.info(f"Active detectors: {list(self.detectors.keys())}")
        self.logger.info("Press 'q' to quit, 's' to screenshot")
        self.logger.info("=" * 50)
        
        try:
            for frame in self.video_stream.frames():
                # Process frame
                processed_frame, detections = self.process_frame(frame)
                
                # Save frame if recording
                if video_writer:
                    video_writer.write(processed_frame)
                
                # Display
                if display:
                    cv2.imshow('Safety System', processed_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        # Screenshot
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        cv2.imwrite(f'screenshot_{timestamp}.jpg', processed_frame)
                        self.logger.info(f"Screenshot saved: screenshot_{timestamp}.jpg")
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        
        finally:
            # Cleanup
            self.video_stream.stop()
            
            if video_writer:
                video_writer.close()
            
            if display:
                cv2.destroyAllWindows()
            
            # Print summary
            if self.alert_system:
                stats = self.alert_system.get_stats()
                self.logger.info("=" * 50)
                self.logger.info("Session Summary")
                self.logger.info(f"Total alerts: {stats['total_alerts']}")
                self.logger.info(f"By severity: {dict(stats['by_severity'])}")
                self.logger.info("=" * 50)
    
    def cleanup(self):
        """Cleanup all resources."""
        for detector in self.detectors.values():
            detector.cleanup()
        
        if self.video_stream:
            self.video_stream.stop()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    logger = setup_logging(log_level='INFO')
    
    print("\n" + "=" * 60)
    print("   REAL-TIME COMPUTER VISION SAFETY SYSTEM")
    print("   Powered by YOLOv8 & MediaPipe")
    print("=" * 60 + "\n")
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line args
    if args.confidence:
        config.setdefault('model', {})['confidence_threshold'] = args.confidence
    
    # Parse resolution
    try:
        width, height = map(int, args.resolution.split('x'))
        resolution = (width, height)
    except ValueError:
        logger.warning(f"Invalid resolution format: {args.resolution}, using 640x480")
        resolution = (640, 480)
    
    # Initialize safety system
    system = SafetySystem(config)
    
    # Initialize detectors
    if not system.initialize_detectors(args.detectors):
        logger.error("No detectors initialized successfully. Exiting.")
        sys.exit(1)
    
    # Run system
    try:
        system.run(
            source=args.source,
            resolution=resolution,
            save_path=args.save,
            display=not args.no_display
        )
    finally:
        system.cleanup()


if __name__ == '__main__':
    main()
