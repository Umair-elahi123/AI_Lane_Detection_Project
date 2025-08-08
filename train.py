from ultralytics import YOLO

def train():
    # 🧠 Load YOLOv8 segmentation model
    model = YOLO("/home/intern-2/lane_detection_project/models/best.pt")  # Change to yolov8m-seg.pt or l if needed

    # 📁 Path to the Roboflow dataset's YAML
    DATASET_PATH = "/home/intern-2/lane_detection_project/Lane-Detection-YOLOv8-2/data.yaml"

    # 🚀 Train the model
    model.train(
        data=DATASET_PATH,
        epochs=10,
        imgsz=410,
        batch=2,
        device=0,
        amp=True  # 0 for GPU, 'cpu' for CPU
    )

if __name__ == '__main__':
    train()
