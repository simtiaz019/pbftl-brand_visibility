from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO, YOLOWorld

BRANDS = ["bkash", "nagad", "cellfin", "telecash", "upay", "rocket"]


@dataclass
class DetectionItem:
    brand: str
    confidence: float
    bbox_xyxy: List[int]
    area_ratio: float


class MFSVisibilityAnalyzer:
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        if model_path and Path(model_path).exists():
            self.model_type = "custom_yolo"
            self.model = YOLO(model_path)
            self.prompt_classes = None
        else:
            self.model_type = "yolo_world"
            self.model = YOLOWorld("yolov8s-worldv2.pt")
            self.prompt_classes = [
                "bkash logo",
                "nagad logo",
                "cellfin logo",
                "telecash logo",
                "upay logo",
                "rocket logo",
            ]
            self.model.set_classes(self.prompt_classes)

    def analyze_image(self, image_bgr: np.ndarray) -> Dict:
        h, w = image_bgr.shape[:2]
        image_area = float(max(h * w, 1))

        result = self.model.predict(
            source=image_bgr,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )[0]

        items: List[DetectionItem] = []
        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = [int(max(0, v)) for v in xyxy]
                bw = max(0, x2 - x1)
                bh = max(0, y2 - y1)
                area_ratio = (bw * bh) / image_area

                if self.model_type == "custom_yolo":
                    brand = result.names.get(cls_id, str(cls_id)).lower()
                else:
                    prompt = self.prompt_classes[cls_id].lower()
                    brand = prompt.replace(" logo", "").strip()

                if brand not in BRANDS:
                    continue

                items.append(
                    DetectionItem(
                        brand=brand,
                        confidence=conf,
                        bbox_xyxy=[x1, y1, x2, y2],
                        area_ratio=area_ratio,
                    )
                )

        summary = self._build_summary(items)
        annotated = self._draw_annotations(image_bgr.copy(), items)

        return {
            "model_type": self.model_type,
            "detections": [item.__dict__ for item in items],
            "summary": summary,
            "annotated_image_bgr": annotated,
        }

    def _build_summary(self, items: List[DetectionItem]) -> Dict:
        by_brand = {
            b: {
                "count": 0,
                "visibility_area_ratio": 0.0,
                "avg_confidence": 0.0,
            }
            for b in BRANDS
        }

        for b in BRANDS:
            brand_items = [x for x in items if x.brand == b]
            if not brand_items:
                continue

            by_brand[b]["count"] = len(brand_items)
            by_brand[b]["visibility_area_ratio"] = float(sum(x.area_ratio for x in brand_items))
            by_brand[b]["avg_confidence"] = float(sum(x.confidence for x in brand_items) / len(brand_items))

        total_count = sum(v["count"] for v in by_brand.values())
        total_ratio = float(sum(v["visibility_area_ratio"] for v in by_brand.values()))

        # Weighted score: more logo area and higher confidence produce higher visibility impact.
        visibility_score = 0.0
        for v in by_brand.values():
            visibility_score += (v["visibility_area_ratio"] * 100.0) * max(v["avg_confidence"], 0.1)

        return {
            "by_brand": by_brand,
            "total_detections": total_count,
            "total_visibility_area_ratio": total_ratio,
            "visibility_score": visibility_score,
        }

    def _draw_annotations(self, image: np.ndarray, items: List[DetectionItem]) -> np.ndarray:
        color_map = {
            "bkash": (255, 0, 255),
            "nagad": (0, 140, 255),
            "cellfin": (0, 255, 255),
            "telecash": (0, 255, 0),
            "upay": (255, 0, 0),
            "rocket": (255, 255, 0),
        }

        for item in items:
            x1, y1, x2, y2 = item.bbox_xyxy
            color = color_map.get(item.brand, (255, 255, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{item.brand} {item.confidence:.2f}"
            cv2.putText(image, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return image
