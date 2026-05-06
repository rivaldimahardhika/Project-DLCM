# ==========================================
# COBB ANGLE CALCULATION - FINAL CODE
# ==========================================

import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import glob

# Load model
model_path = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\models\best.pt"
model = YOLO(model_path)


def get_centroids(image_path):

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
    apex_index = 0

    for i, (cx, cy) in enumerate(centroids):

        x_curve = np.polyval(curve, cy)
        dev = abs(cx - x_curve)

        if dev > max_dev:
            max_dev = dev
            apex_index = i

    return apex_index


def slope(p1, p2):
    return (p2[1] - p1[1]) / (p2[0] - p1[0] + 1e-6)

def cobb_angle(p1, p2, p3, p4):

    m1 = slope(p1, p2)
    m2 = slope(p3, p4)

    theta = abs(
        np.degrees(
            np.arctan(m1) - np.arctan(m2)
        )
    )

    # Ambil sudut dalam
    if theta > 90:
        theta = 180 - theta

    return theta


def calculate_cobb(image_path):

    centroids = get_centroids(image_path)
    apex_idx = find_apex(centroids)

    # Vertebra atas & bawah apex
    upper = centroids[max(apex_idx - 2, 0)]
    upper2 = centroids[max(apex_idx - 1, 0)]

    lower = centroids[min(apex_idx + 1, len(centroids)-1)]
    lower2 = centroids[min(apex_idx + 2, len(centroids)-1)]

    angle = cobb_angle(upper, upper2, lower, lower2)

    print(f"\nCobb Angle: {angle:.2f}°")

    return angle


if __name__ == "__main__":

    folder = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\dataset\test\images"
    image_path = glob.glob(folder + "/*.jpg")[0]

    calculate_cobb(image_path)
