import cv2
import torch
from ultralytics import YOLO
from preprocess import preprocess_frame
def detect_stream(input_path, output_path):
    model = YOLO('models/yolov8-seg.pt')
    if torch.cuda.is_available():
        model.to('cuda')
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        yield None, "\u274C Could not open video."
        return
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 480))
        results = model(frame, stream=True)
        result = next(results)
        annotated = preprocess_frame(result)
        if out is None:
            h, w, _ = annotated.shape
            out = cv2.VideoWriter(output_path, fourcc, 30.0, (w, h))
        out.write(annotated)
        processed_frames += 1
        _, buffer = cv2.imencode('.jpg', annotated)
        frame_bytes = buffer.tobytes()
        progress = int((processed_frames / total_frames) * 100)
        yield frame_bytes, f"{progress}% done"
    cap.release()
    if out:
        out.release()