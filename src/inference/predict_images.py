from ultralytics import YOLO

model = YOLO(
r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\models\best.pt"
)

results = model.predict(
    source=r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\dataset\test\images",
    save=True,
    conf=0.25,
    project=r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\outputs",
    name="predictions"
)
