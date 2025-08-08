import cv2
import torch
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from ultralytics import YOLO

from ultralytics.nn.tasks import SegmentationModel
from ultralytics.nn.modules.conv import Conv, Concat
from ultralytics.nn.modules.block import (
    Bottleneck, C2f, SPPF, C3, C3TR, C3x, Proto,
)
from torch.nn import (
    ModuleList, Sequential, Conv2d, BatchNorm2d, MaxPool2d, Upsample, SiLU,
)

from preprocess import preprocess_frame

torch.serialization.add_safe_globals([
    SegmentationModel, Conv, Concat, Bottleneck, C2f, SPPF, C3,
    C3TR, C3x, Proto, ModuleList, Sequential, Conv2d,
    BatchNorm2d, Upsample, MaxPool2d, SiLU,
])

def detect(input_path, output_path):
    print("\U0001F4C1 Lane Detection Video Processor")
    print(f"\U0001F3AC Input video:  {input_path}")
    print(f"\U0001F4BE Output video: {output_path}")

    model = YOLO('models/yolov8-seg.pt')
    if torch.cuda.is_available():
        model.to('cuda')

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"\u274C Error: Cannot open video file {input_path}")
        return

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))  # Downscale to reduce lag
        results = model(frame, stream=True)
        result = next(results)
        annotated_frame = preprocess_frame(result)

        if out is None:
            height, width, _ = annotated_frame.shape
            out = cv2.VideoWriter(output_path, fourcc, 30.0, (width, height))

        out.write(annotated_frame)

    cap.release()
    if out:
        out.release()

    print(f"\u2705 Detection complete. Output saved to: {output_path}")