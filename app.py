"""
Flask Web Application for YOLOv9 Thyroid Cancer Detection
Deploy YOLOv9 model for thyroid cancer detection in ultrasound images
"""

from flask import Flask, render_template, request, send_file, jsonify
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from ultralytics import YOLO
import os
from datetime import datetime
import io
from pathlib import Path


# Initialize Flask app
app = Flask(__name__)

from flask import send_from_directory  # make sure this import is at the top

# Add this route to serve result images
@app.route('/results/<filename>')
def serve_result(filename):
    """Serve result images for preview in HTML"""
    return send_from_directory(RESULTS_FOLDER, filename)

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'gif', 'tiff'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# Create folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Load YOLOv9 model
try:
    MODEL_PATH = 'best.pt'
    if os.path.exists(MODEL_PATH):
        model = YOLO(MODEL_PATH)
        print(f"✓ Model loaded successfully from {MODEL_PATH}")
    else:
        print(f"⚠ Warning: Model file '{MODEL_PATH}' not found.")
        model = None
except Exception as e:
    print(f"✗ Error loading model: {str(e)}")
    model = None

# Define class colors for visualization
CLASS_COLORS = {
    'TC': (0, 0, 255),      # Red for Thyroid Cancer
    'Normal': (0, 255, 0),  # Green for Normal
}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_image_with_yolo(image_path):
    """
    Process image with YOLOv9 model and return predictions
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        dict: Contains processed image, predictions, and metadata
    """
    if model is None:
        return {
            'success': False,
            'error': 'Model not loaded. Please ensure best.pt is in the project root.'
        }
    
    try:
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return {'success': False, 'error': 'Failed to read image file'}
        
        original_height, original_width = image.shape[:2]
        
        # Run YOLOv9 inference
        results = model(image_path, conf=0.2)
        
        # Process results
        predictions = []
        annotated_image = image.copy()
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]

                # Custom Override Logic:
                # If predicted as 'Normal' but confidence is < 30%, force it to 'TC'
                if class_name.strip().lower() == 'normal' and confidence < 0.3:
                    old_conf = confidence
                    class_name = 'TC'
                    confidence = 1.0 - old_conf
                    print(f"INFO: Overriding Low-Confidence Normal ({old_conf:.2%}) to TC ({confidence:.2%})")

                # Store prediction
                predictions.append({
                    'class': class_name,
                    'confidence': round(confidence, 4),
                    'bbox': [x1, y1, x2, y2]
                })
                
                # Draw bounding box
                # Robust color mapping (Case-insensitive)
                class_lookup = class_name.strip().lower()
                if class_lookup == 'normal':
                    color = (0, 255, 0)  # Green
                elif class_lookup == 'tc':
                    color = (0, 0, 255)  # Red
                else:
                    color = (255, 255, 0) # Fallback Cyan
                
                print(f"DEBUG: Detected {class_name} (ID: {class_id}) -> Using color {color}")
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                
                # Put label with background
                label = f"{class_name} ({confidence:.2%})"
                label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                cv2.rectangle(annotated_image, 
                            (x1, y1 - label_size[1] - baseline - 5),
                            (x1 + label_size[0], y1),
                            color, -1)
                
                cv2.putText(annotated_image, label, (x1, y1 - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Save annotated image
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"result_{timestamp}.jpg"
        result_path = os.path.join(RESULTS_FOLDER, filename)
        
        # If no detections were made, just report no abnormalities
        if not predictions:
            print("INFO: No abnormalities detected.")
            
        cv2.imwrite(result_path, annotated_image)
        
        return {
            'success': True,
            'predictions': predictions,
            'result_path': result_path,
            'filename': filename,
            'image_info': {
                'width': original_width,
                'height': original_height,
                'total_detections': len(predictions)
            }
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': f'Error processing image: {str(e)}'
        }

@app.route('/')
def index():
    """Render home page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and processing"""
    
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No selected file'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': f'Invalid file type. Allowed types: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400
    
    try:
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        result = process_image_with_yolo(filepath)
        
        if result['success']:
            return jsonify({
                'success': True,
                'predictions': result['predictions'],
                'result_filename': result['filename'],
                'image_info': result['image_info'],
                'message': f"Detection complete! Found {result['image_info']['total_detections']} region(s)."
            }), 200
        else:
            return jsonify({'success': False, 'error': result['error']}), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': f'Server error: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_result(filename):
    """Download annotated image"""
    try:
        result_path = os.path.join(RESULTS_FOLDER, secure_filename(filename))
        
        if not os.path.exists(result_path):
            return jsonify({'error': 'File not found'}), 404
        
        return send_file(
            result_path,
            mimetype='image/jpeg',
            as_attachment=True,
            download_name=f'thyroid_detection_{filename}'
        )
    except Exception as e:
        return jsonify({'error': f'Download error: {str(e)}'}), 500

@app.route('/model-status')
def model_status():
    """Check model loading status"""
    return jsonify({
        'model_loaded': model is not None,
        'model_path': 'best.pt',
        'status': 'Ready' if model is not None else 'Not loaded'
    })

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({
        'success': False,
        'error': f'File too large. Maximum size: {MAX_FILE_SIZE / (1024*1024):.0f}MB'
    }), 413

if __name__ == '__main__':
    print("\n" + "="*50)
    print("YOLOv9 Thyroid Cancer Detection System")
    print("="*50)
    print(f"Model Status: {'✓ Loaded' if model is not None else '✗ Not loaded'}")
    print(f"Upload Folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print(f"Results Folder: {os.path.abspath(RESULTS_FOLDER)}")
    print("="*50)
    print("Starting Flask server...")
    print("Access the application at: http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)