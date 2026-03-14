import requests
import base64
import os
import cv2
import numpy as np

print("Testing backend API...")
# Create a valid white PNG image and base64 encode it
img = np.zeros((100, 100, 3), dtype=np.uint8)
img.fill(255)
_, buffer = cv2.imencode('.png', img)
b64_str = base64.b64encode(buffer).decode('utf-8')
data_uri = "data:image/png;base64," + b64_str

response = requests.post("http://localhost:5000/scan", json={"image": data_uri})
print(f"Status Code: {response.status_code}")
print(f"Response: {response.json()}")
