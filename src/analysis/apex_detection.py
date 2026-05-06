# ==========================================
# APEX DETECTION - FINAL CODE
# ==========================================

import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import glob

# Load model
model_path = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\models\best.pt"
model = YOLO(model_path)


def get_vertebra_centroids(image_path):

    results = model(image_path)
    centroids = []

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, classes):
            if int(cls) == 0:
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                centroids.append((cx, cy))

    return sorted(centroids, key=lambda x: x[1])


def find_apex(centroids):

    x = [p[0] for p in centroids]
    y = [p[1] for p in centroids]

    curve = np.polyfit(y, x, 3)

    max_dev = 0
    apex = None

    for cx, cy in centroids:

        x_curve = np.polyval(curve, cy)
        deviation = abs(cx - x_curve)

        if deviation > max_dev:
            max_dev = deviation
            apex = (cx, cy)

    return apex, curve


def plot_apex(image_path):

    centroids = get_vertebra_centroids(image_path)
    apex, curve = find_apex(centroids)

    x = [p[0] for p in centroids]
    y = [p[1] for p in centroids]

    y_new = np.linspace(min(y), max(y), 200)
    x_new = np.polyval(curve, y_new)

    plt.figure(figsize=(5, 10))
    plt.scatter(x, y, label="Centroid")
    plt.plot(x_new, y_new, label="Spine Curve")

    # Plot apex
    plt.scatter(apex[0], apex[1],
                color="red",
                s=100,
                label="Apex")

    plt.gca().invert_yaxis()
    plt.legend()
    plt.title("Apex Detection")
    plt.show()


if __name__ == "__main__":

    folder = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\dataset\test\images"
    image_path = glob.glob(folder + "/*.jpg")[0]

    plot_apex(image_path)
