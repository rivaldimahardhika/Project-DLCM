from ultralytics import YOLO

# Load pretrained model
model = YOLO("yolov8n.pt")

# Training
model.train(
    data=r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\dataset\scoliosis.yaml",
    epochs=40,
    imgsz=640,
    batch=4,
    project=r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\models",
    name="scoliosis_detection"
)
