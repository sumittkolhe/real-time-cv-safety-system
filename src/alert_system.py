"""
Alert System Module.
Handles notifications and logging for safety events.
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Callable
from collections import defaultdict
import threading

from .detector import Detection


logger = logging.getLogger('SafetySystem')


class AlertSystem:
    """
    Alert system for safety event notifications.
    
    Features:
    - Cooldown to prevent alert spam
    - Multiple output channels (console, file, callback)
    - Alert severity levels
    - Alert history tracking
    """
    
    # Alert severity mapping
    SEVERITY_LEVELS = {
        'safe': 0,
        'info': 1,
        'warning': 2,
        'danger': 3,
        'critical': 4
    }
    
    def __init__(
        self,
        log_file: Optional[str] = None,
        cooldown_seconds: float = 5.0,
        min_severity: str = 'warning'
    ):
        """
        Initialize alert system.
        
        Args:
            log_file: Path to log file (optional).
            cooldown_seconds: Seconds between same-type alerts.
            min_severity: Minimum severity to trigger alerts.
        """
        self.log_file = log_file
        self.cooldown_seconds = cooldown_seconds
        self.min_severity = min_severity
        
        # Track last alert times per type
        self.last_alerts = defaultdict(float)
        
        # Alert history
        self.history = []
        self.max_history = 1000
        
        # Callbacks for external integrations
        self.callbacks: List[Callable] = []
        
        # Thread lock for thread-safe operations
        self.lock = threading.Lock()
        
        # Setup file logging if specified
        if log_file:
            self._setup_file_logging(log_file)
    
    def _setup_file_logging(self, log_file: str):
        """Setup file handler for alert logging."""
        try:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            self.file_handler = logging.FileHandler(log_file)
            self.file_handler.setLevel(logging.INFO)
            self.file_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            )
            
            # Create separate logger for alerts
            self.alert_logger = logging.getLogger('SafetyAlerts')
            self.alert_logger.addHandler(self.file_handler)
            self.alert_logger.setLevel(logging.INFO)
            
        except Exception as e:
            logger.error(f"Failed to setup alert file logging: {e}")
    
    def trigger(self, detection: Detection) -> bool:
        """
        Trigger an alert based on detection.
        
        Args:
            detection: Detection that triggered the alert.
            
        Returns:
            True if alert was triggered, False if cooldown active.
        """
        severity = detection.category
        
        # Check minimum severity
        if self.SEVERITY_LEVELS.get(severity, 0) < self.SEVERITY_LEVELS.get(self.min_severity, 2):
            return False
        
        # Check cooldown
        alert_key = f"{detection.class_name}_{severity}"
        current_time = datetime.now().timestamp()
        
        with self.lock:
            last_alert_time = self.last_alerts.get(alert_key, 0)
            
            if current_time - last_alert_time < self.cooldown_seconds:
                return False
            
            self.last_alerts[alert_key] = current_time
        
        # Create alert record
        alert = {
            'timestamp': datetime.now().isoformat(),
            'class_name': detection.class_name,
            'confidence': detection.confidence,
            'severity': severity,
            'bbox': detection.bbox,
            'metadata': detection.metadata
        }
        
        # Add to history
        with self.lock:
            self.history.append(alert)
            if len(self.history) > self.max_history:
                self.history.pop(0)
        
        # Log alert
        self._log_alert(alert)
        
        # Trigger callbacks
        for callback in self.callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
        
        return True
    
    def _log_alert(self, alert: dict):
        """Log an alert to console and file."""
        severity = alert['severity']
        message = (
            f"[{severity.upper()}] {alert['class_name']} detected "
            f"(confidence: {alert['confidence']:.2f})"
        )
        
        # Console output with color coding
        if severity == 'danger' or severity == 'critical':
            logger.warning(f"🚨 {message}")
        elif severity == 'warning':
            logger.info(f"⚠️  {message}")
        else:
            logger.info(f"ℹ️  {message}")
        
        # File output
        if hasattr(self, 'alert_logger'):
            self.alert_logger.info(json.dumps(alert))
    
    def add_callback(self, callback: Callable):
        """
        Add a callback function for alerts.
        
        Args:
            callback: Function that takes an alert dict as argument.
        """
        self.callbacks.append(callback)
    
    def remove_callback(self, callback: Callable):
        """Remove a callback function."""
        if callback in self.callbacks:
            self.callbacks.remove(callback)
    
    def get_history(self, limit: int = 100) -> List[dict]:
        """
        Get recent alert history.
        
        Args:
            limit: Maximum number of alerts to return.
            
        Returns:
            List of recent alerts.
        """
        with self.lock:
            return list(self.history[-limit:])
    
    def get_stats(self) -> dict:
        """
        Get alert statistics.
        
        Returns:
            Dictionary with alert counts by type and severity.
        """
        with self.lock:
            stats = {
                'total_alerts': len(self.history),
                'by_severity': defaultdict(int),
                'by_class': defaultdict(int)
            }
            
            for alert in self.history:
                stats['by_severity'][alert['severity']] += 1
                stats['by_class'][alert['class_name']] += 1
            
            return dict(stats)
    
    def clear_history(self):
        """Clear alert history."""
        with self.lock:
            self.history.clear()
            self.last_alerts.clear()
    
    def export_history(self, filepath: str):
        """
        Export alert history to JSON file.
        
        Args:
            filepath: Output file path.
        """
        with self.lock:
            with open(filepath, 'w') as f:
                json.dump(self.history, f, indent=2)
        
        logger.info(f"Exported {len(self.history)} alerts to {filepath}")
