from roboflow import Roboflow

# ✅ Authenticate with your API key
rf = Roboflow(api_key="YVPZPiuMNY2EKNqASSrg")

# 🎯 Select the project and version
project = rf.workspace("lane-detection-pcnyg").project("lane-detection-vtuqf")
version = project.version(3)

# ⬇️ Download the dataset in YOLOv8 format
dataset = version.download("yolov8")

print("✅ Dataset downloaded to:", dataset.location)

