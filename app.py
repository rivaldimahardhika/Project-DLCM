# ==========================================
# IMPORT LIBRARY
# ==========================================
import streamlit as st
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import glob
import matplotlib.pyplot as plt

# ==========================================
# LOAD MODEL
# ==========================================
model = YOLO("models/best.pt")


# ==========================================
# FUNCTION: GET CENTROIDS
# ==========================================
def get_centroids(image_path):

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
# FUNCTION: ANALYZE SPINE (APEX + COBB)
# ==========================================
def analyze_spine(centroids):

    x = [p[0] for p in centroids]
    y = [p[1] for p in centroids]

    # Curve fitting
    curve = np.polyfit(y, x, 3)

    deviations = []
    for cx, cy in centroids:
        x_curve = np.polyval(curve, cy)
        deviations.append(cx - x_curve)

    apex_idx = np.argmax(np.abs(deviations))
    apex = centroids[apex_idx]
    apex_dev = deviations[apex_idx]

    # Cobb calculation
    upper = centroids[max(apex_idx - 2, 0)]
    upper2 = centroids[max(apex_idx - 1, 0)]
    lower = centroids[min(apex_idx + 1, len(centroids)-1)]
    lower2 = centroids[min(apex_idx + 2, len(centroids)-1)]

    def slope(p1, p2):
        return (p2[1] - p1[1]) / (p2[0] - p1[0] + 1e-6)

    m1 = slope(upper, upper2)
    m2 = slope(lower, lower2)

    theta = abs(np.degrees(np.arctan(m1) - np.arctan(m2)))

    if theta > 90:
        theta = 180 - theta

    return theta, apex, apex_dev, curve, x, y


# ==========================================
# FUNCTION: CLASSIFICATION
# ==========================================
def classify(angle):

    if angle < 10:
        return "Normal"
    elif angle <= 20:
        return "Mild Scoliosis"
    elif angle <= 40:
        return "Moderate Scoliosis"
    else:
        return "Severe Scoliosis"


# ==========================================
# STREAMLIT UI
# ==========================================
st.title("Analisis Skoliosis YOLOv8 + Cobb Angle")

uploaded = st.file_uploader(
    "Upload Gambar X-ray Tulang Belakang",
    type=["jpg", "jpeg", "png"]
)

if uploaded:

    image = Image.open(uploaded)

    # Simpan temp file
    ext = uploaded.name.split(".")[-1]
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
    image.convert("RGB").save(temp.name)

    # ==============================
    # DETEKSI BOUNDING BOX
    # ==============================
    results = model.predict(source=temp.name, save=True, conf=0.25)

    save_dir = results[0].save_dir
    detected = glob.glob(str(save_dir) + "/*.jpg")[0]

    # Layout horizontal
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_column_width=True)

    with col2:
        st.subheader("Bounding Box Detection")
        st.image(detected, use_column_width=True)

    # ==============================
    # ANALISIS SPINE
    # ==============================
    centroids = get_centroids(temp.name)

    if len(centroids) < 4:
        st.error("Deteksi vertebra tidak cukup.")
    else:

        angle, apex, apex_dev, curve, x, y = analyze_spine(centroids)
        level = classify(angle)

        # ==============================
        # METRIC HORIZONTAL
        # ==============================
        col3, col4, col5 = st.columns(3)

        col3.metric("Cobb Angle", f"{angle:.2f}°")
        col4.metric("Tingkat", level)

        direction = "Kanan" if apex_dev > 0 else "Kiri"
        col5.metric("Arah Kurva", direction)

        st.write(f"Deviasi Apex: {abs(apex_dev):.2f} pixel")

    