# ==========================================
# SPINE CURVE FITTING - FINAL CODE
# ==========================================

import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import glob

# ==========================================
# 1. LOAD MODEL
# ==========================================
model_path = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\models\best.pt"
model = YOLO(model_path)


# ==========================================
# 2. AMBIL CENTROID VERTEBRA
# ==========================================
def get_vertebra_centroids(image_path):

    results = model(image_path)
    centroids = []

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, classes):
            if int(cls) == 0:  # Vertebra
                x1, y1, x2, y2 = box

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                centroids.append((cx, cy))

    return sorted(centroids, key=lambda x: x[1])


# ==========================================
# 3. FIT SPINE CURVE
# ==========================================
def fit_spine_curve(centroids):

    x = [p[0] for p in centroids]
    y = [p[1] for p in centroids]

    # Polynomial orde 3 (kurva halus)
    curve = np.polyfit(y, x, 3)

    return curve, x, y


# ==========================================
# 4. VISUALISASI KURVA
# ==========================================
def plot_spine_curve(image_path):

    centroids = get_vertebra_centroids(image_path)

    if len(centroids) < 3:
        print("Centroid tidak cukup untuk membuat kurva.")
        return

    curve, x, y = fit_spine_curve(centroids)

    # Generate kurva halus
    y_new = np.linspace(min(y), max(y), 200)
    x_new = np.polyval(curve, y_new)

    # Plot
    plt.figure(figsize=(5, 10))
    plt.scatter(x, y, label="Centroid Vertebra")
    plt.plot(x_new, y_new, label="Spine Curve")

    plt.gca().invert_yaxis()
    plt.legend()
    plt.title("Spine Curve Fitting")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.show()


# ==========================================
# 5. MAIN TEST
# ==========================================
if __name__ == "__main__":

    folder = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\dataset\test\images"

    images = glob.glob(folder + "/*.jpg")

    image_path = images[0]

    print("Testing image:")
    print(image_path)

    plot_spine_curve(image_path)
