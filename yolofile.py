import cv2
import numpy as np
import os
import logging
import json
import threading
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from ultralytics import YOLO
import albumentations as A
import matplotlib.pyplot as plt
from flask import Flask, render_template, Response, jsonify
import plotly.express as px
import pandas as pd
import base64
import io
from collections import deque

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server-side plotting
import matplotlib.pyplot as plt

# Configuration
class Config:
    """Global configuration settings."""
    PORT = 5000
    HISTORY_SIZE = 1000  # Number of detections to keep in memory
    DASHBOARD_UPDATE_INTERVAL = 1  # Seconds

class DefectConfig:
    """Configuration for defect types and their characteristics."""
    DEFECT_CLASSES = [
        {
            'name': 'Broken_button',
            'severity': 0.8,
            'repair_complexity': 0.7,
            'economic_impact': 0.6,
            'color': (0, 0, 255)  # Red
        },

        {
            'name': 'Color_defect',
            'severity': 0.6,
            'repair_complexity': 0.5,
            'economic_impact': 0.7,
            'color': (255, 0, 0)  # Blue
        },
        {
            'name': 'Hole',
            'severity': 0.9,
            'repair_complexity': 0.8,
            'economic_impact': 0.9,
            'color': (255, 0, 255)  # Magenta
        }
    ]
    
    @staticmethod
    def get_defect_by_name(name):
        """Get defect config by name."""
        for defect in DefectConfig.DEFECT_CLASSES:
            if defect['name'] == name:
                return defect
        return None
    
    @staticmethod
    def get_defect_by_index(index):
        """Get defect config by class index."""
        if 0 <= index < len(DefectConfig.DEFECT_CLASSES):
            return DefectConfig.DEFECT_CLASSES[index]
        return None

class ImagePreprocessor:
    """Advanced image preprocessing and augmentation utility."""
    
    @staticmethod
    def create_transform():
        """
        Create augmentation and preprocessing pipeline using Albumentations.
        
        Returns:
            A.Compose: Transformation pipeline for image preprocessing
        """
        return A.Compose([
            # Auto-orientation (handled by Albumentations)
            A.LongestMaxSize(max_size=640),
            A.PadIfNeeded(min_height=640, min_width=640, border_mode=cv2.BORDER_CONSTANT),
            
            # Grayscale conversion (CRT phosphor-like)
            A.ToGray(p=1.0),
            
            # Histogram equalization for auto-contrast
            A.Equalize(p=1.0),
            
            # Random rotation options
            A.RandomRotate90(p=1.0),
            A.Rotate(limit=15, p=1.0),
            
            # Exposure adjustment
            A.RandomBrightnessContrast(
                brightness_limit=0.1,
                contrast_limit=0,
                p=1.0
            ),
        ])

    @staticmethod
    def preprocess_frame(frame):
        """
        Preprocess a single frame with the defined transformations.
        
        Args:
            frame (np.ndarray): Input image frame
        
        Returns:
            np.ndarray: Preprocessed image
        """
        transform = ImagePreprocessor.create_transform()
        transformed = transform(image=frame)
        return transformed['image']

class TextileDefectLogger:
    """Advanced logging system for defect tracking."""
    
    def __init__(self, log_dir: str = 'logs'):
        # Create logs directory
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s: %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, f'defect_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def log_defect_detection(self, defect: Dict[str, Any]):
        """Log individual defect detection."""
        self.logger.info(f"Defect Detected: {defect['name']} (Confidence: {defect['confidence']:.2f})")

class DefectReportGenerator:
    """Generates comprehensive reports for detected defects."""
    
    @staticmethod
    def generate_report(defect_history: List[Dict[str, Any]], output_dir: str = 'reports'):
        """Create a detailed defect analysis report."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Calculate statistics
        total_defects = len(defect_history)
        defect_counts = {}
        
        # Filename with timestamp
        report_path = os.path.join(output_dir, f'defect_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        
        with open(report_path, 'w') as report_file:
            report_file.write("--- Textile Defect Intelligence Report ---\n\n")
            report_file.write(f"Total Defects Detected: {total_defects}\n\n")
            
            # Aggregate defect statistics
            for defect in defect_history:
                defect_type = defect['name']
                defect_counts[defect_type] = defect_counts.get(defect_type, 0) + 1
            
            # Defect type breakdown
            report_file.write("Defect Type Breakdown:\n")
            for defect_type, count in defect_counts.items():
                percentage = (count / total_defects * 100) if total_defects > 0 else 0
                report_file.write(f"{defect_type}: {count} ({percentage:.2f}%)\n")
        
        return report_path

class TextileDefectDetector:
    """Core defect detection system using YOLO."""
    
    def __init__(self, 
                 model_path: str, 
                 confidence_threshold: float = 0.5,
                 camera_index: int = 0):
        """
        Initialize the defect detection system.
        
        :param model_path: Path to the trained YOLO model
        :param confidence_threshold: Minimum confidence for detection
        :param camera_index: Camera index for video capture
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.camera_index = camera_index
        
        # Initialize components
        self.logger = TextileDefectLogger()
        self.defect_history = deque(maxlen=Config.HISTORY_SIZE)
        
        # Current frame and processed frame
        self.current_frame = None
        self.processed_frame = None
        self.latest_defect_frame = None
        
        # Counters and stats
        self.defect_counts = {defect['name']: 0 for defect in DefectConfig.DEFECT_CLASSES}
        self.total_inspected = 0
        self.detection_start_time = datetime.now()
        
        # Status flags
        self.running = False
        self.detection_thread = None
        
        # Load YOLO model
        try:
            self.model = YOLO(model_path)
            self.logger.logger.info(f"Model loaded successfully from {model_path}")
        except Exception as e:
            self.logger.logger.error(f"Model loading failed: {e}")
            raise
    
    def _preprocess_frame(self, frame):
        """Preprocess frame for consistent model input."""
        frame_resized = cv2.resize(frame, (640, 384))
        return frame_resized

    def _draw_detections(self, frame, results):
        """Visualize defect detections on the frame."""
        annotated_frame = frame.copy()
        defects_in_frame = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get detection details
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Get defect information
                defect = DefectConfig.DEFECT_CLASSES[cls]
                
                # Bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), defect['color'], 2)
                
                # Add label with defect type and confidence
                label = f"{defect['name']} ({conf:.2f})"
                cv2.putText(annotated_frame, label, (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, 
                            defect['color'], 2)
                
                # Log and store defect
                defect_entry = {
                    'name': defect['name'],
                    'timestamp': datetime.now(),
                    'confidence': conf,
                    'severity': defect['severity'],
                    'repair_complexity': defect['repair_complexity'],
                    'economic_impact': defect['economic_impact'],
                    'position': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
                }
                
                self.defect_history.append(defect_entry)
                self.defect_counts[defect['name']] += 1
                self.logger.log_defect_detection(defect_entry)
                defects_in_frame.append(defect_entry)
        
        # Add frame metadata
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated_frame, f"Time: {timestamp}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        total_defects = sum(self.defect_counts.values())
        cv2.putText(annotated_frame, f"Total Defects: {total_defects}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # If defects were found, save this as the latest defect frame
        if defects_in_frame:
            self.latest_defect_frame = annotated_frame.copy()
        
        return annotated_frame, defects_in_frame

    def start_detection(self):
        """Start the detection process in a separate thread."""
        if not self.running:
            self.running = True
            self.detection_thread = threading.Thread(target=self._detection_loop)
            self.detection_thread.daemon = True
            self.detection_thread.start()
            self.logger.logger.info("Detection thread started")
    
    def stop_detection(self):
        """Stop the detection process."""
        self.running = False
        if self.detection_thread:
            self.detection_thread.join(timeout=1.0)
            self.logger.logger.info("Detection thread stopped")
    
    def _detection_loop(self):
        """Main detection loop running in a separate thread."""
        # Open camera once at the beginning
        cap = cv2.VideoCapture(self.camera_index)
        
        if not cap.isOpened():
            self.logger.logger.error(f"Unable to open camera {self.camera_index}")
            self.running = False
            return
        
        # For Raspberry Pi, you might need to set camera properties:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 384)
        
        self.logger.logger.info("Starting textile defect detection loop...")
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                self.logger.logger.warning("Failed to capture frame")
                time.sleep(0.1)
                continue
            
            self.current_frame = frame.copy()
            self.processed_frame = self._preprocess_frame(frame)  # Make sure this gets updated
            self.total_inspected += 1
            
            try:
                results = self.model(self.processed_frame, conf=self.confidence_threshold)
                
                with_detections, _ = self._draw_detections(self.processed_frame, results)
                self.processed_frame = with_detections  # Update the processed frame
                
            except Exception as detection_error:
                self.logger.logger.error(f"Defect detection error: {detection_error}")
        
        # Only release the camera when we're done
        cap.release()
        self.logger.logger.info("Detection loop stopped")
    
    def get_dashboard_data(self):
        """Get data for the dashboard."""
        now = datetime.now()
        runtime = (now - self.detection_start_time).total_seconds()
        
        # Calculate metrics
        total_defects = sum(self.defect_counts.values())
        defect_rate = (total_defects / max(1, self.total_inspected)) * 100
        
        # Get recent defects
        recent_defects = list(self.defect_history)[-10:]
        
        # Prepare defect breakdown
        defect_breakdown = []
        for defect_type, count in self.defect_counts.items():
            if total_defects > 0:
                percentage = (count / total_defects) * 100
            else:
                percentage = 0
                
            defect_info = DefectConfig.get_defect_by_name(defect_type)
            if defect_info:
                defect_breakdown.append({
                    'name': defect_type,
                    'count': count,
                    'percentage': percentage,
                    'severity': defect_info['severity'],
                    'repair_complexity': defect_info['repair_complexity'],
                    'economic_impact': defect_info['economic_impact']
                })
        
        # Calculate time-based metrics (defects in last hour, etc.)
        one_hour_ago = now - timedelta(hours=1)
        defects_last_hour = sum(1 for d in self.defect_history if d['timestamp'] > one_hour_ago)
        
        # Current status
        if self.running:
            status = "Active"
        else:
            status = "Stopped"
        
        return {
            'status': status,
            'total_inspected': self.total_inspected,
            'total_defects': total_defects,
            'defect_rate': defect_rate,
            'runtime_seconds': runtime,
            'defects_last_hour': defects_last_hour,
            'recent_defects': recent_defects,
            'defect_breakdown': defect_breakdown,
            'timestamp': now.strftime("%Y-%m-%d %H:%M:%S")
        }
    
    def get_latest_frame_jpeg(self):
        """Get the latest processed frame as JPEG bytes."""
        if self.processed_frame is None:
            # Return a blank frame if no processed frame is available
            blank = np.ones((384, 640, 3), dtype=np.uint8) * 255
            cv2.putText(blank, "No camera feed available", (150, 192), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            _, buffer = cv2.imencode('.jpg', blank)
            return buffer.tobytes()
        
        _, buffer = cv2.imencode('.jpg', self.processed_frame)
        return buffer.tobytes()
    
    def get_latest_frame_jpeg(self):
        cap = cv2.VideoCapture(0)  # Use the correct index if not 0
        ret, frame = cap.read()
        if ret:
            _, buffer = cv2.imencode('.jpg', frame)
            cap.release()
            return buffer.tobytes()
        cap.release()
        return None  # Return None if capture fails
    
    def get_latest_frame_jpeg(self):
        """Get the latest processed frame as JPEG bytes."""
        if self.processed_frame is None:
            # Return a blank frame if no processed frame is available
            blank = np.ones((384, 640, 3), dtype=np.uint8) * 255
            cv2.putText(blank, "No camera feed available", (150, 192), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            _, buffer = cv2.imencode('.jpg', blank)
            return buffer.tobytes()
        
        _, buffer = cv2.imencode('.jpg', self.processed_frame)
        return buffer.tobytes()

    def get_latest_defect_image_jpeg(self):
        """Get the latest defect frame as JPEG bytes."""
        if self.latest_defect_frame is None:
            # Return a blank frame if no defect frame is available
            blank = np.ones((384, 640, 3), dtype=np.uint8) * 255
            cv2.putText(blank, "No defects detected yet", (150, 192), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            _, buffer = cv2.imencode('.jpg', blank)
            return buffer.tobytes()
        
        _, buffer = cv2.imencode('.jpg', self.latest_defect_frame)
        return buffer.tobytes()
        
    def get_trend_data(self):
        """Get time-based defect trend data."""
        now = datetime.now()
        time_bins = {}
        interval = timedelta(minutes=10)  # 10-minute intervals
        
        for defect in self.defect_history:
            time_diff = now - defect['timestamp']
            bin_index = int(time_diff.total_seconds() // (10 * 60))
            time_key = f"{bin_index * 10}m ago"
            time_bins[time_key] = time_bins.get(time_key, 0) + 1
        
        return [{'time': k, 'count': v} for k, v in sorted(time_bins.items(), key=lambda x: x[0])]

    def get_severity_distribution(self):
        """Get distribution of defects by severity level."""
        severity_counts = {'Low': 0, 'Medium': 0, 'High': 0}
        for defect in self.defect_history:
            severity = defect['severity']
            if severity >= 0.7:
                severity_counts['High'] += 1
            elif severity >= 0.4:
                severity_counts['Medium'] += 1
            else:
                severity_counts['Low'] += 1
        return severity_counts

    def get_prediction_metrics(self):
        """Simple prediction of defect rate based on recent history."""
        recent_defects = [d for d in self.defect_history if (datetime.now() - d['timestamp']).total_seconds() < 3600]  # Last hour
        recent_count = len(recent_defects)
        predicted_rate = (recent_count / max(1, self.total_inspected)) * 100 * 60  # Per hour projection
        return {'predicted_hourly_rate': predicted_rate}

# Flask Web Application for Dashboard
app = Flask(__name__)

# Global detector instance
detector = None

@app.route('/')
def index():
    """Render the main dashboard."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            if detector:
                frame = detector.get_latest_frame_jpeg()
                if frame:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
                else:
                    blank = np.ones((384, 640, 3), dtype=np.uint8) * 255
                    _, buffer = cv2.imencode('.jpg', blank)
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.1)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/defect_image')
def defect_image():
    """Route for the latest defect image."""
    def generate():
        while True:
            if detector:
                frame = detector.get_latest_defect_image_jpeg()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(1.0)  # Update less frequently
    
    return Response(generate(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/dashboard_data')
def dashboard_data():
    """API endpoint for dashboard data."""
    if detector:
        return jsonify(detector.get_dashboard_data())
    return jsonify({'error': 'Detector not initialized'})

@app.route('/api/start_detection')
def start_detection():
    """API endpoint to start detection."""
    if detector:
        detector.start_detection()
        return jsonify({'status': 'Detection started'})
    return jsonify({'error': 'Detector not initialized'})

@app.route('/api/stop_detection')
def stop_detection():
    """API endpoint to stop detection."""
    if detector:
        detector.stop_detection()
        return jsonify({'status': 'Detection stopped'})
    return jsonify({'error': 'Detector not initialized'})


@app.route('/api/defect_chart')
def defect_chart():
    """Generate a bar chart of defect counts using matplotlib."""
    if detector:
        try:
            data = []
            names = []
            values = []
            colors = []
            
            for defect_type, count in detector.defect_counts.items():
                if count > 0:
                    defect_info = DefectConfig.get_defect_by_name(defect_type)
                    names.append(defect_type)
                    values.append(count)
                    
                    # Create a color based on severity
                    if defect_info:
                        severity = defect_info['severity']
                        # Red for high severity, yellow for medium, green for low
                        if severity > 0.7:
                            colors.append('red')
                        elif severity > 0.4:
                            colors.append('orange')
                        else:
                            colors.append('green')
                    else:
                        colors.append('blue')
            
            # Create a simple plot
            plt.figure(figsize=(6, 3))
            if not names:
                plt.text(0.5, 0.5, 'No defects detected yet', 
                         horizontalalignment='center',
                         verticalalignment='center',
                         transform=plt.gca().transAxes)
            else:
                bars = plt.bar(names, values, color=colors)
                plt.xticks(rotation=45, ha='right')
                plt.title('Defects by Type')
                plt.tight_layout()
            
            # Save to bytes
            img_bytes = io.BytesIO()
            plt.savefig(img_bytes, format='png')
            plt.close()  # Close the figure to free memory
            img_bytes.seek(0)
            img_base64 = base64.b64encode(img_bytes.read()).decode('utf-8')
            return jsonify({'chart_base64': img_base64})
        except Exception as e:
            print(f"Chart generation error: {e}")
            return jsonify({'error': f'Chart generation failed: {str(e)}'})
    
    return jsonify({'error': 'Detector not initialized'})

@app.route('/api/trend_chart')
def trend_chart():
    """Generate a trend chart of defects over time using matplotlib."""
    if detector:
        try:
            trend_data = detector.get_trend_data()
            times = []
            counts = []
            
            for item in trend_data:
                times.append(item['time'])
                counts.append(item['count'])
            
            plt.figure(figsize=(6, 3))
            if not times:
                plt.text(0.5, 0.5, 'No trend data available', 
                         horizontalalignment='center',
                         verticalalignment='center',
                         transform=plt.gca().transAxes)
            else:
                plt.plot(times, counts, marker='o', linestyle='-', color='blue')
                plt.title('Defect Trend (10-min Intervals)')
                plt.xlabel('Time Ago')
                plt.ylabel('Defect Count')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
            
            img_bytes = io.BytesIO()
            plt.savefig(img_bytes, format='png')
            plt.close()
            img_bytes.seek(0)
            img_base64 = base64.b64encode(img_bytes.read()).decode('utf-8')
            return jsonify({'chart_base64': img_base64})
        except Exception as e:
            print(f"Trend chart error: {e}")
            return jsonify({'error': f'Chart generation failed: {str(e)}'})
    
    return jsonify({'error': 'Detector not initialized'})

@app.route('/api/severity_chart')
def severity_chart():
    """Generate a pie chart of defect severity distribution using matplotlib."""
    if detector:
        try:
            severity_data = detector.get_severity_distribution()
            labels = list(severity_data.keys())
            sizes = list(severity_data.values())
            
            plt.figure(figsize=(4, 3))
            if sum(sizes) == 0:
                plt.text(0.5, 0.5, 'No severity data available', 
                         horizontalalignment='center',
                         verticalalignment='center',
                         transform=plt.gca().transAxes)
            else:
                # Define colors for severity levels
                colors = ['green', 'orange', 'red']
                plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', 
                       shadow=True, startangle=90)
                plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
                plt.title('Defect Distribution by Severity')
                plt.tight_layout()
            
            img_bytes = io.BytesIO()
            plt.savefig(img_bytes, format='png')
            plt.close()
            img_bytes.seek(0)
            img_base64 = base64.b64encode(img_bytes.read()).decode('utf-8')
            return jsonify({'chart_base64': img_base64})
        except Exception as e:
            print(f"Severity chart error: {e}")
            return jsonify({'error': f'Chart generation failed: {str(e)}'})
    
    return jsonify({'error': 'Detector not initialized'})
    
@app.route('/api/prediction_metrics')
def prediction_metrics():
    """Return prediction metrics."""
    if detector:
        return jsonify(detector.get_prediction_metrics())
    return jsonify({'error': 'Detector not initialized'})

if __name__ == "__main__":
    # Set up the model path - adjust this to your actual model path
    model_path = "best.pt"
    
    # Initialize the detector
    detector = TextileDefectDetector(model_path=model_path, confidence_threshold=0.65, camera_index=0)
    
    # Start detection
    detector.start_detection()
    
    # Run the Flask application with threaded=True for better performance
    app.run(debug=False, host='0.0.0.0', port=7003, threaded=True)
