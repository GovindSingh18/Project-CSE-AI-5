import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import random
import datetime
import base64
import cv2
import numpy as np

# Set the static folder to the parent directory where the frontend files are located
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
CORS(app)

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
        np_arr = np.frombuffer(decoded_image, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
             return jsonify({'error': 'Failed to decode image'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 400

    # 1. Face Detection using OpenCV Haar cascades
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    faces_count = len(faces_detected)

    # Base Metrics Variables
    avg_diff = 0
    max_diff = 0
    fft_score = 0
    chroma_variance = 0
    base_fake_pct = 0
    gan = "NONE"

    try:
        # 2. Advanced Heuristic Analysis: Error Level Analysis (ELA)
        # Deepfakes often have different compression levels or noise characteristics in the manipulated areas (like faces)
        _, encoded_90 = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        img_90 = cv2.imdecode(encoded_90, cv2.IMREAD_COLOR)
        diff = cv2.absdiff(img, img_90)
        avg_diff = np.mean(diff)
        max_diff = np.max(diff)

        # 3. Frequency Domain Analysis (FFT) for GAN artifacts
        # GAN generated faces often have distinct high-frequency noise profiles in the frequency domain
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1e-8)
        
        # Look for abnormal spikes in high frequencies (corners/outer edges of the shifted spectrum)
        h, w = magnitude_spectrum.shape
        cy, cx = h//2, w//2
        # Mask out the low frequencies (center of the spectrum)
        mask = np.ones((h, w), np.uint8)
        cv2.circle(mask, (cx, cy), min(h, w)//4, 0, -1)
        high_freq_components = magnitude_spectrum * mask
        fft_score = np.mean(high_freq_components) * 2  # Scaled for weighing

        # 4. Chrominance (YCbCr) Inconsistency Analysis
        # Fake faces are often pasted on. The edges of the box or contour often have chrominance mismatches
        img_ycbcr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        _, Cb, Cr = cv2.split(img_ycbcr)
        chroma_variance = (np.var(Cb) + np.var(Cr)) / 2

        # 5. Blur/Sharpness Detection (Laplacian Variance)
        # Deepfakes often suffer from over-smoothing or local blurring artifacts
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 6. Multi-Heuristic Weighted Calculation
        # Combine the ELA, FFT, Croma, and Blur scores into a single probability
        
        # ELA Factor: High ELA diffs indicate manipulation. Drastically reduced sensitivity.
        ela_factor = min(100, max(0, (avg_diff - 3.5) * 3))  # Highly tuned for standard JPEGs
        
        # FFT Factor: High frequency noise indicates GAN generation. Drastically reduced sensitivity.
        fft_factor = min(100, max(0, (fft_score - 35) * 1.5))   
        
        # Chroma Factor: Deviation from natural skin chrominance variance. Drastically broadened safe zone.
        chroma_anomaly = max(0, abs(chroma_variance - 130) - 60)  # Huge safe zone
        chroma_factor = min(100, chroma_anomaly * 0.5)
        
        # Blur Factor: Unusually low or extremely high laplacian variance can be suspicious
        blur_factor = 0
        if laplacian_var < 15:  # Extremely blurry
             blur_factor = min(100, (15 - laplacian_var) * 2)
        elif laplacian_var > 3000: # Insanely sharp/noisy
             blur_factor = min(100, (laplacian_var - 3000) * 0.01)
        
        # Weights Adjusted: ELA (35%), FFT (40%), Chroma (15%), Blur (10%)
        base_fake_pct = (ela_factor * 0.35) + (fft_factor * 0.40) + (chroma_factor * 0.15) + (blur_factor * 0.10)

        # Baseline offset for pure realism (starts at 2% instead of 0%)
        base_fake_pct += 2.0


        # 7. Face Region Specific Analysis
        if faces_count == 0:
            # If no faces are found, halve the threat probability (this tool is for faces)
            base_fake_pct *= 0.5
        else:
            face_ela_diffs = []
            face_laplacian_vars = []
            for (x, y, w_face, h_face) in faces_detected:
                face_ela_roi = diff[y:y+h_face, x:x+w_face]
                face_ela_diffs.append(np.mean(face_ela_roi))
                
                face_gray_roi = gray[y:y+h_face, x:x+w_face]
                face_laplacian_vars.append(cv2.Laplacian(face_gray_roi, cv2.CV_64F).var())
            
            if face_ela_diffs:
                avg_face_diff = np.mean(face_ela_diffs)
                # If face ELA is much noisier than background ELA, it is highly suspicious!
                if avg_face_diff > (avg_diff * 2.5 + 2.0): # Huge threshold so it rarely triggers a false positive
                     base_fake_pct += 10 # Halved penalty
                     gan = "TRACE" # Only flag a trace, not detected outright, to avoid instant alarms
                     
            if face_laplacian_vars:
                avg_face_lap = np.mean(face_laplacian_vars)
                # Face is significantly blurrier than the whole image -> possible faceswap
                if avg_face_lap < (laplacian_var * 0.15): # Extreme blur difference
                     base_fake_pct += 10 
                     if gan == "NONE": gan = "TRACE"
    except Exception as e:
        print(f"Error during heuristic analysis: {e}")
        # Not returning 400 here, we'll just fall back to safe default scores if math fails

    # 7. Clamp and Finalize Metrics
    # Clamp between 0.1 and 99.9 for realism
    deepfakePct = float(min(99.9, max(0.1, base_fake_pct)))
    
    # Categorize based on deepfakePct
    isThreat = deepfakePct > 65  # Raised from 55
    isSuspicious = 40 <= deepfakePct <= 65 # Raised lower bound from 25 to 40
    
    # Confidence (How confident the system is in its assessment. Driven by strong FFT / ELA signals)
    confidence = int(min(99, max(60, 100 - abs(deepfakePct - 50))))
    if isThreat: confidence = int(min(99, max(85, deepfakePct)))
    
    if gan == "NONE":
        gan = "DETECTED" if isThreat else ("TRACE" if isSuspicious else "NONE")

    compression = int(min(100, max(0, 100 - avg_diff * 4))) # Guess original compression quality
    
    now = datetime.datetime.now()
    timestamp = now.strftime("%H:%M:%S")
    
    return jsonify({
        'isThreat': isThreat,
        'isSuspicious': isSuspicious,
        'confidence': confidence,
        'deepfakePct': round(deepfakePct, 1),
        'faces': faces_count,
        'gan': gan,
        'compression': compression,
        'timestamp': timestamp,
        'ela_max': float(max_diff),
        'ela_avg': float(avg_diff)
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
