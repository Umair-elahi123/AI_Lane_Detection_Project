# detect_rtsp_stream.py
import cv2
import time
import torch
from ultralytics import YOLO
from preprocess import preprocess_frame  # your preprocessing logic

def detect_rtsp(rtsp_url):
    print(f"🔗 Connecting to stream: {rtsp_url}")
    model = YOLO('models/yolov8-seg.pt')

    # Move model to GPU if available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    print(f"✅ Model running on: {device.upper()}")

    # Open RTSP stream
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        yield None, "❌ Failed to open RTSP stream."
        return

    frame_count = 0
    last_infer_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            yield None, "⚠️ Stream disconnected or no frame received."
            time.sleep(1)  # Give some delay and retry
            continue

        # Optional: Skip every 2nd frame to speed up processing
        if frame_count % 2 != 0:
            frame_count += 1
            continue

        # Resize frame for faster processing
        frame = cv2.resize(frame, (640, 480))

        # Inference
        results = model.predict(frame, device=device, verbose=True, stream=False)[0]

        # Preprocess/annotate
        processed_frame = preprocess_frame(results)

        # FPS/lag monitoring
        curr_time = time.time()
        fps = 1 / (curr_time - last_infer_time)
        last_infer_time = curr_time

        # Display FPS on frame (optional)
        cv2.putText(processed_frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        yield processed_frame, f"📸 Frame {frame_count} | FPS: {fps:.2f}"
        frame_count += 1

    cap.release()
