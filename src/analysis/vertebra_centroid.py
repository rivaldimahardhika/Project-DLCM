# ==========================================
# VERTEBRA CENTROID EXTRACTION - FINAL CODE
# ==========================================

from ultralytics import YOLO
import numpy as np
import glob
import os

# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================
model_path = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\models\best.pt"
model = YOLO(model_path)


# ==========================================
# 2. FUNCTION: GET CENTROIDS
# ==========================================
def get_vertebra_centroids(image_path):

    results = model(image_path)

    centroids = []

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, classes):

            # Class 0 = Vertebra
            if int(cls) == 0:
                x1, y1, x2, y2 = box

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                centroids.append((cx, cy))

    return centroids


# ==========================================
# 3. FUNCTION: SORT CENTROIDS (TOP → BOTTOM)
# ==========================================
def sort_centroids(centroids):

    return sorted(centroids, key=lambda x: x[1])


# ==========================================
# 4. MAIN TEST SCRIPT
# ==========================================
if __name__ == "__main__":

    # Folder test images
    folder = r"C:\Users\rival\OneDrive\Dokumen\Tugas\SEMESTER 6\ProjectDLCM\dataset\test\images"

    # Ambil semua gambar
    images = glob.glob(folder + "/*.jpg")

    print(f"\nJumlah gambar test: {len(images)}")

    # Ambil 1 gambar untuk demo
    image_path = images[0]

    print("\nTesting image:")
    print(image_path)

    # Ekstrak centroid
    centroids = get_vertebra_centroids(image_path)

    print("\nCentroid Sebelum Sorting:")
    for c in centroids:
        print(c)

    # Sorting
    centroids_sorted = sort_centroids(centroids)

    print("\nCentroid Setelah Sorting (Atas → Bawah):")
    for c in centroids_sorted:
        print(c)
