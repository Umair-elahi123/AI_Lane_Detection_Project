from ultralytics import YOLO
import os

def evaluate():
    # 🔍 Load the fine-tuned model
    model = YOLO("/home/intern-2/lane_detection_project/models/yolov8-seg.pt")

    # 📁 Path to dataset.yaml used during training
    DATASET_PATH = "/home/intern-2/lane_detection_project/Lane-Detection-YOLOv8-2/data.yaml"

    # 📊 Evaluate model performance on validation set
    metrics = model.val(data=DATASET_PATH)

    # ✅ Display key metrics
    print("\n📈 Evaluation Results:")
    print(f"Precision:   {metrics.box.precision:.4f}")
    print(f"Recall:      {metrics.box.recall:.4f}")
    print(f"mAP@0.5:     {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95:{metrics.box.map:.4f}")

    # 📂 Optional: Check visual results
    results_dir = model.val(save=True).save_dir
    print(f"\n🖼️ Visualizations saved in: {results_dir}")

if __name__ == '__main__':
    evaluate()
