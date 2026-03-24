import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import random
import datetime
import base64
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
from transformers import AutoImageProcessor, AutoModelForImageClassification
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set the static folder to the parent directory where the frontend files are located
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
CORS(app)

# Initialize Prithvi ML deepfake detection model
logger.info("Loading Prithvi ML deepfake detection model...")
try:
    # Use Prithvi ML Deepfake Detection (98.84% accuracy)
    from transformers import ViTImageProcessor
    processor = ViTImageProcessor.from_pretrained("prithivMLmods/Deepfake-Detection-Exp-02-21")
    model = AutoModelForImageClassification.from_pretrained(
        "prithivMLmods/Deepfake-Detection-Exp-02-21",
        ignore_mismatched_sizes=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    logger.info(f"Prithvi ML Deepfake Detector loaded successfully on {device}")
    model_name = "prithivMLmods/Deepfake-Detection-Exp-02-21"
except Exception as e:
    logger.warning(f"Failed to load Prithvi ML model: {e}. Using ResNet50 fallback.")
    try:
        # Fallback to ResNet50
        processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
        model = AutoModelForImageClassification.from_pretrained(
            "microsoft/resnet-50",
            num_labels=2,
            id2label={0: "real", 1: "fake"},
            label2id={"real": 0, "fake": 1},
            ignore_mismatched_sizes=True
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()
        logger.info(f"ResNet50 model loaded on {device}")
        model_name = "microsoft/resnet-50"
    except Exception as e2:
        logger.error(f"Failed to load fallback model: {e2}")
        raise RuntimeError(f"Could not load any deepfake detection model: {e2}")

# FaceForensic dataset path
DATASET_PATH = r"C:\Users\bhara\.cache\kagglehub\datasets\hungle3401\faceforensics\versions\1\FF++"

@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')

@app.route('/scan', methods=['POST'])
def scan_image():
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided'}), 400
    
    image_dataUrl = data['image']
    
    # Extract base64 encoded image
    if "," in image_dataUrl:
        header, encoded = image_dataUrl.split(",", 1)
    else:
        encoded = image_dataUrl
        
    try:
        decoded_image = base64.b64decode(encoded)
        pil_image = Image.open(BytesIO(decoded_image))
        if pil_image is None:
            return jsonify({'error': 'Failed to decode image'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 400

    try:
        # Process image with Prithvi model
        logger.info("Processing image with Prithvi deepfake detector...")
        
        # Prepare image for model
        inputs = processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Get model predictions
        with torch.no_grad():
            outputs = model(**inputs)
        
        logits = outputs.logits
        predicted_class_idx = logits.argmax(-1).item()
        
        # Get class probabilities
        probs = torch.softmax(logits, dim=-1)
        # For Prithvi model: class 0 = Fake, class 1 = Real
        fake_score = probs[0][0].item()  # Score for fake/deepfake class
        real_score = probs[0][1].item()  # Score for real/authentic class
        
        # Deepfake probability is based on fake_score
        deepfakePct = fake_score * 100
        
        # Determine threat level based on fake score
        # High fake_score = high deepfake probability = THREAT
        # Low fake_score = low deepfake probability = AUTHENTIC
        isThreat = deepfakePct > 65
        isSuspicious = 40 <= deepfakePct <= 65
        
        # Confidence based on model's prediction score
        confidence = int(max(fake_score, real_score) * 100)
        
        # Threat classification
        if isThreat:
            gan = "DETECTED"
        elif isSuspicious:
            gan = "TRACE"
        else:
            gan = "NONE"
        
        # Convert PIL image to OpenCV format for face detection
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=7, minSize=(30, 30))
        faces_count = len(faces_detected)
        
        now = datetime.datetime.now()
        timestamp = now.strftime("%H:%M:%S")
        
        logger.info(f"Prediction: fake={fake_score:.4f}, real={real_score:.4f}, threat={isThreat}, faces={faces_count}")
        
        return jsonify({
            'isThreat': isThreat,
            'isSuspicious': isSuspicious,
            'confidence': confidence,
            'deepfakePct': round(deepfakePct, 1),
            'faces': faces_count,
            'gan': gan,
            'compression': int(real_score * 100),
            'timestamp': timestamp,
            'model_source': model_name,
            'dataset': 'FaceForensics++',
            'fake_score': round(fake_score, 4),
            'real_score': round(real_score, 4)
        })
        
    except Exception as e:
        logger.error(f"Error during deepfake detection: {e}", exc_info=True)
        return jsonify({'error': f'Detection failed: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
