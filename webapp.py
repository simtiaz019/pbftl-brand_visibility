from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app.detector import MFSVisibilityAnalyzer

st.set_page_config(page_title="Bangladesh MFS Brand Visibility", layout="wide")
st.title("Bangladesh MFS Brand Visibility Analyzer")
st.caption("Brands: bKash, Nagad, CellFin, Telecash, Upay, Rocket")

st.sidebar.header("Settings")
custom_model_path = st.sidebar.text_input(
    "Custom YOLO model path (.pt)",
    value="models/best.pt",
    help="If not found, app uses YOLO-World zero-shot model.",
)
conf = st.sidebar.slider("Confidence threshold", min_value=0.05, max_value=0.9, value=0.25, step=0.05)
iou = st.sidebar.slider("IoU threshold", min_value=0.1, max_value=0.9, value=0.45, step=0.05)

@st.cache_resource
def get_analyzer(model_path: str, conf_th: float, iou_th: float):
    path = model_path if Path(model_path).exists() else None
    return MFSVisibilityAnalyzer(model_path=path, confidence_threshold=conf_th, iou_threshold=iou_th)

analyzer = get_analyzer(custom_model_path, conf, iou)
st.info(f"Model in use: {analyzer.model_type}")

uploaded = st.file_uploader("Upload shop image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    file_bytes = uploaded.read()
    arr = cv2.imdecode(np.frombuffer(file_bytes, dtype="uint8"), cv2.IMREAD_COLOR)

    if arr is None:
        st.error("Could not read image file.")
        st.stop()

    result: Dict = analyzer.analyze_image(arr)
    annotated = cv2.cvtColor(result["annotated_image_bgr"], cv2.COLOR_BGR2RGB)

    c1, c2 = st.columns([2, 1])

    with c1:
        st.image(annotated, caption="Detected brand logos", use_container_width=True)

    with c2:
        summary = result["summary"]
        st.metric("Visibility score", f"{summary['visibility_score']:.2f}")
        st.metric("Total detections", summary["total_detections"])
        st.metric("Total area ratio", f"{summary['total_visibility_area_ratio']:.4f}")

    rows = []
    for brand, values in result["summary"]["by_brand"].items():
        rows.append(
            {
                "brand": brand,
                "count": values["count"],
                "visibility_area_ratio": round(values["visibility_area_ratio"], 6),
                "avg_confidence": round(values["avg_confidence"], 4),
            }
        )

    st.subheader("Brand-wise analysis")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("Raw detections (JSON)")
    st.json({"model_type": result["model_type"], "detections": result["detections"]})
else:
    st.write("Upload an image to start analysis.")
