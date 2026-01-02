"""
Video Stream Handler.
Unified handler for webcam, video files, and network streams.
"""

import threading
import queue
import time
from typing import Optional, Tuple, Generator
import numpy as np
import cv2
import logging


logger = logging.getLogger('SafetySystem')


class VideoStream:
    """
    Unified video stream handler with threading support.
    
    Supports:
    - Webcam input (source=0, 1, etc.)
    - Video file input (source='path/to/video.mp4')
    - RTSP/HTTP streams (source='rtsp://...')
    """
    
    def __init__(
        self,
        source: str | int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        buffer_size: int = 10
    ):
        """
        Initialize video stream.
        
        Args:
            source: Video source (camera index, file path, or URL).
            frame_width: Target frame width.
            frame_height: Target frame height.
            buffer_size: Frame buffer size for threading.
        """
        self.source = source
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.buffer_size = buffer_size
        
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=buffer_size)
        self.is_running = False
        self.thread = None
        
        self.fps = 30.0
        self.frame_count = 0
        self.actual_width = frame_width
        self.actual_height = frame_height
    
    def start(self) -> bool:
        """
        Start the video stream.
        
        Returns:
            True if stream started successfully.
        """
        try:
            # Parse source
            if isinstance(self.source, str):
                if self.source.lower() == 'webcam':
                    self.cap = cv2.VideoCapture(0)
                elif self.source.isdigit():
                    self.cap = cv2.VideoCapture(int(self.source))
                else:
                    # File or URL
                    self.cap = cv2.VideoCapture(self.source)
            else:
                self.cap = cv2.VideoCapture(self.source)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open video source: {self.source}")
                return False
            
            # Configure capture
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Get actual properties
            self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            
            logger.info(
                f"Video stream started: {self.actual_width}x{self.actual_height} @ {self.fps:.1f} FPS"
            )
            
            # Start capture thread
            self.is_running = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            
            return True
            
        except Exception as e:
            logger.error(f"Error starting video stream: {e}")
            return False
    
    def _capture_loop(self):
        """Background thread for capturing frames."""
        while self.is_running:
            if self.cap is None or not self.cap.isOpened():
                break
            
            ret, frame = self.cap.read()
            
            if not ret:
                # End of video or error
                if isinstance(self.source, str) and not self.source.startswith(('rtsp', 'http')):
                    # Video file ended - loop
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            
            # Resize if needed
            if (frame.shape[1] != self.frame_width or 
                frame.shape[0] != self.frame_height):
                frame = cv2.resize(frame, (self.frame_width, self.frame_height))
            
            # Add to queue (drop oldest if full)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            
            self.frame_queue.put(frame)
            self.frame_count += 1
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the stream.
        
        Returns:
            Tuple of (success, frame).
        """
        if not self.is_running:
            return False, None
        
        try:
            frame = self.frame_queue.get(timeout=1.0)
            return True, frame
        except queue.Empty:
            return False, None
    
    def read_sync(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame synchronously (without threading).
        
        Returns:
            Tuple of (success, frame).
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None
        
        ret, frame = self.cap.read()
        
        if ret and (frame.shape[1] != self.frame_width or 
                    frame.shape[0] != self.frame_height):
            frame = cv2.resize(frame, (self.frame_width, self.frame_height))
        
        return ret, frame
    
    def frames(self) -> Generator[np.ndarray, None, None]:
        """
        Generator that yields frames from the stream.
        
        Yields:
            Frames as numpy arrays.
        """
        while self.is_running:
            ret, frame = self.read()
            if ret and frame is not None:
                yield frame
            else:
                break
    
    def stop(self):
        """Stop the video stream."""
        self.is_running = False
        
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        # Clear queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        
        logger.info("Video stream stopped")
    
    def get_properties(self) -> dict:
        """Get stream properties."""
        return {
            'source': self.source,
            'width': self.actual_width,
            'height': self.actual_height,
            'fps': self.fps,
            'frame_count': self.frame_count
        }
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class VideoWriter:
    """Helper class for saving processed video."""
    
    def __init__(
        self,
        output_path: str,
        fps: float = 30.0,
        frame_size: Tuple[int, int] = (640, 480),
        codec: str = 'mp4v'
    ):
        """
        Initialize video writer.
        
        Args:
            output_path: Output file path.
            fps: Frames per second.
            frame_size: Frame size (width, height).
            codec: Video codec.
        """
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec
        self.writer = None
    
    def open(self) -> bool:
        """Open the video writer."""
        try:
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self.writer = cv2.VideoWriter(
                self.output_path,
                fourcc,
                self.fps,
                self.frame_size
            )
            return self.writer.isOpened()
        except Exception as e:
            logger.error(f"Failed to open video writer: {e}")
            return False
    
    def write(self, frame: np.ndarray):
        """Write a frame."""
        if self.writer is not None and self.writer.isOpened():
            # Resize if needed
            if (frame.shape[1], frame.shape[0]) != self.frame_size:
                frame = cv2.resize(frame, self.frame_size)
            self.writer.write(frame)
    
    def close(self):
        """Close the video writer."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
    
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
