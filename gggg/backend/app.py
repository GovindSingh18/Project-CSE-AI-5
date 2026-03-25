import os
import datetime
import base64
import logging

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
CORS(app)

_classifier = None

def get_classifier():
    global _classifier
    if _classifier is not None:
        return _classifier
    from transformers import pipeline
    try:
        logger.info("Loading dima806/deepfake_vs_real_image_detection")
        _classifier = pipeline("image-classification",
                               model="dima806/deepfake_vs_real_image_detection")
        logger.info("Model loaded")
    except Exception as e:
        logger.error(f"Model load failed: {e}")
    return _classifier

try:
    get_classifier()
except Exception as e:
    logger.error(f"Startup error: {e}")


@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')


@app.route('/scan', methods=['POST'])
def scan_image():
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided'}), 400

    image_dataUrl = data['image']
    encoded = image_dataUrl.split(",", 1)[1] if "," in image_dataUrl else image_dataUrl

    try:
        decoded_bytes = base64.b64decode(encoded)
        np_arr  = np.frombuffer(decoded_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Failed to decode image'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 400

    # ── Face crop for better model accuracy ─────────────────────────────────
    gray_pre = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    fc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces_pre = fc.detectMultiScale(gray_pre, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    # If face found, crop with padding and run model on face region
    # This removes background/borders that confuse the model
    if len(faces_pre) > 0:
        x, y, fw, fh = faces_pre[0]
        pad = int(max(fw, fh) * 0.4)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_bgr.shape[1], x + fw + pad)
        y2 = min(img_bgr.shape[0], y + fh + pad)
        face_crop = img_bgr[y1:y2, x1:x2]
        pil_img = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
        logger.info(f"Running model on face crop {face_crop.shape}")
    else:
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        logger.info("No face found, using full image")

    # ── ML model ──────────────────────────────────────────────────────────────
    ml_fake_prob = 0.5
    model_used   = False
    try:
        clf = get_classifier()
        if clf:
            results      = clf(pil_img)
            label_scores = {r['label'].lower(): r['score'] for r in results}
            logger.info(f"Model raw: {label_scores}")
            ml_fake_prob = label_scores.get('fake', 1.0 - label_scores.get('real', 0.5))
            model_used   = True
    except Exception as e:
        logger.error(f"Inference error: {e}")

    # ── ELA heuristic ─────────────────────────────────────────────────────────
    avg_diff = 0.0
    max_diff = 0.0
    try:
        _, enc90 = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        img90    = cv2.imdecode(enc90, cv2.IMREAD_COLOR)
        diff     = cv2.absdiff(img_bgr, img90)
        avg_diff = float(np.mean(diff))
        max_diff = float(np.max(diff))
    except Exception:
        pass

    # ── Face detection ────────────────────────────────────────────────────────
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces       = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    faces_count = len(faces)

    compression = int(min(100, max(0, 100 - avg_diff * 4)))

    # ── Final score ───────────────────────────────────────────────────────────
    deepfake_score = ml_fake_prob if model_used else min(1.0, avg_diff / 20.0)
    deepfakePct    = round(float(min(99.9, max(0.1, deepfake_score * 100))), 1)

    logger.info(f"ml={ml_fake_prob:.3f} final={deepfakePct}%")

    isThreat     = deepfakePct > 60
    isSuspicious = 35 <= deepfakePct <= 60

    confidence = int(min(99, max(60, 100 - abs(deepfakePct - 50) * 0.8)))
    if isThreat:
        confidence = int(min(99, max(85, deepfakePct)))

    gan       = "DETECTED" if isThreat else ("TRACE" if isSuspicious else "NONE")
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")

    return jsonify({
        'isThreat':    isThreat,
        'isSuspicious': isSuspicious,
        'confidence':  confidence,
        'deepfakePct': deepfakePct,
        'faces':       faces_count,
        'gan':         gan,
        'compression': compression,
        'timestamp':   timestamp,
        'ela_avg':     avg_diff,
        'ela_max':     max_diff,
        'model_used':  model_used,
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

