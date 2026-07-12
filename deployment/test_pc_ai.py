import cv2
import numpy as np
import onnxruntime as ort
import os
import sys

# 🧠 Load the trained ONNX model weights that your PC just generated
MODEL_PATH = "deployment/vein_model.onnx"
ort_session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])

def open_camera():
    # Prefer DirectShow on Windows to avoid MSMF frame-grab issues.
    if sys.platform.startswith("win"):
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if camera.isOpened():
            return camera

    # Fallback to default backend.
    camera = cv2.VideoCapture(0)
    if camera.isOpened():
        return camera

    # Last attempt with DirectShow.
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if camera.isOpened():
        print("⚠️ Default camera backend failed; using CAP_DSHOW fallback.")
        return camera
    return camera


# 📷 Open your PC's built-in webcam (0 is usually the default internal webcam)
cap = open_camera()

if not cap.isOpened():
    print("❌ Error: Could not open your PC's webcam with either default or CAP_DSHOW backend.")
    exit()

window_name = "PC AI Test - Left: Original | Right: AI Vein Mask"
display_available = True

try:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
except cv2.error:
    display_available = False

if display_available:
    print("🚀 AI Live Preview Started! Press 'q' on your keyboard to quit.")
else:
    os.makedirs("deployment", exist_ok=True)
    print("⚠️ OpenCV GUI is unavailable (headless mode).")
    print("Saving preview snapshots to deployment/pc_ai_preview_latest.jpg every 30 frames.")
    print("Press Ctrl+C to stop.")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        # On some Windows systems MSMF intermittently fails; retry once with CAP_DSHOW.
        cap.release()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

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
    
    # Show both the original camera feed and the AI's prediction side-by-side
    original_resized = cv2.resize(frame, (640, 480))
    combined_view = np.hstack((original_resized, cv2.cvtColor(final_view, cv2.COLOR_GRAY2BGR)))

    if display_available:
        cv2.imshow(window_name, combined_view)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        frame_count += 1
        if frame_count % 30 == 0:
            cv2.imwrite("deployment/pc_ai_preview_latest.jpg", combined_view)

cap.release()
if display_available:
    cv2.destroyAllWindows()
print("👋 Preview closed cleanly.")