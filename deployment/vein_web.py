import cv2
import numpy as np
import subprocess
import time
import shutil
import onnxruntime as ort
from flask import Flask, Response

CAMERA_CMD = [
    "rpicam-vid", "-t", "0", "--inline", 
    "--width", "640", "--height", "480", 
    "--codec", "mjpeg", "--listen", "-o", "tcp://0.0.0.0:8888"
]

app = Flask(__name__)

camera_process = None

print("Starting Camera Driver Backend Process...")
if shutil.which("rpicam-vid"):
    camera_process = subprocess.Popen(CAMERA_CMD)
    time.sleep(2)
    cap = cv2.VideoCapture("tcp://127.0.0.1:8888")
else:
    # Windows/laptop fallback when Raspberry Pi camera binary is unavailable.
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Camera source could not be opened. On Windows, check if a webcam is available.")

# 🧠 Point the ONNX Runtime engine directly to our compiled neural graph weights
MODEL_PATH = "deployment/vein_model.onnx"
ort_session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])

def generate_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # --- EDGE DEEP LEARNING INFERENCE PIPELINE ---
        # 1. Convert frame to gray and scale down to model dimension size (256x256)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (256, 256))
        
        # 2. Reshape to meet standard 4D batch array: [Batch, Channel, Height, Width]
        input_data = resized.astype(np.float32) / 255.0
        input_tensor = np.expand_dims(np.expand_dims(input_data, axis=0), axis=0)

        # 3. Process frame via AI inference model graph layers
        ort_inputs = {ort_session.get_inputs()[0].name: input_tensor}
        ort_outs = ort_session.run(None, ort_inputs)
        
        # 4. Extract array values and threshold continuous probability values to true binary (0 vs 255)
        prediction = ort_outs[0][0][0]  
        binary_mask = (prediction > 0.5).astype(np.uint8) * 255  
        
        # 5. Up-scale back to display standard window size
        final_view = cv2.resize(binary_mask, (640, 480))
        
        # Encode array bytes to stream out to Flask web interface
        ret, buffer = cv2.imencode('.jpg', final_view)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return "<h1>Vein Detector Live (Deep Learning Inference Mode)</h1><img src='/video_feed' width='640'>"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    finally:
        if camera_process is not None:
            camera_process.kill()
        cap.release()