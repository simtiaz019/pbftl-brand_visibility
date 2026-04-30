import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
from ultralytics import YOLOWorld

BRANDS = ["bkash", "nagad", "cellfin", "telecash", "upay", "rocket"]
PROMPTS = [
    "bkash logo",
    "bKash payment logo",
    "nagad logo",
    "Nagad payment logo",
    "cellfin logo",
    "cellfin payment sign",
    "telecash logo",
    "telecash payment logo",
    "upay logo",
    "Upay payment logo",
    "rocket logo",
    "Dutch Bangla Rocket logo",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def ensure_dirs(dataset_root: Path) -> None:
    for split in ["train", "val", "test"]:
        (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def xyxy_to_yolo(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[float, float, float, float]:
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return xc / w, yc / h, bw / w, bh / h


def prompt_to_brand(prompt: str) -> str:
    p = prompt.lower()
    if "bkash" in p:
        return "bkash"
    if "nagad" in p:
        return "nagad"
    if "cellfin" in p:
        return "cellfin"
    if "telecash" in p:
        return "telecash"
    if "upay" in p:
        return "upay"
    if "rocket" in p:
        return "rocket"
    return ""


def run_predict(model: YOLOWorld, img, conf: float, iou: float, imgsz: int):
    return model.predict(source=img, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]


def process_split(
    model: YOLOWorld,
    dataset_root: Path,
    split: str,
    conf: float,
    iou: float,
    skip_empty: bool,
) -> Tuple[int, int, int]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    if not image_dir.exists():
        return 0, 0, 0

    image_count = 0
    nonempty_count = 0
    total_boxes = 0

    for img_path in image_dir.iterdir():
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        image_count += 1

        pred1 = run_predict(model, img, conf=conf, iou=iou, imgsz=1280)
        img2 = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        pred2 = run_predict(model, img2, conf=max(0.02, conf * 0.6), iou=iou, imgsz=1536)

        lines: List[str] = []
        seen = set()

        for pred, scale_x, scale_y in [(pred1, 1.0, 1.0), (pred2, 1.5, 1.5)]:
            if pred.boxes is None or len(pred.boxes) == 0:
                continue

            for box in pred.boxes:
                prompt_id = int(box.cls.item())
                prompt = PROMPTS[prompt_id]
                brand = prompt_to_brand(prompt)
                if brand not in BRANDS:
                    continue
                cls_id = BRANDS.index(brand)

                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                if scale_x != 1.0:
                    x1 /= scale_x
                    x2 /= scale_x
                    y1 /= scale_y
                    y2 /= scale_y

                x1 = int(max(0, min(round(x1), w - 1)))
                y1 = int(max(0, min(round(y1), h - 1)))
                x2 = int(max(0, min(round(x2), w - 1)))
                y2 = int(max(0, min(round(y2), h - 1)))

                if x2 <= x1 or y2 <= y1:
                    continue

                key = (cls_id, x1 // 4, y1 // 4, x2 // 4, y2 // 4)
                if key in seen:
                    continue
                seen.add(key)

                xc, yc, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        out_txt = label_dir / f"{img_path.stem}.txt"
        if lines:
            out_txt.write_text("\n".join(lines), encoding="utf-8")
            nonempty_count += 1
            total_boxes += len(lines)
        elif skip_empty:
            if out_txt.exists():
                out_txt.unlink()
        else:
            out_txt.write_text("", encoding="utf-8")

    return image_count, nonempty_count, total_boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap YOLO labels using YOLO-World zero-shot")
    parser.add_argument("--dataset", default="datasets/mfs")
    parser.add_argument("--conf", type=float, default=0.08)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--skip-empty", action="store_true", help="Do not create txt files when no detections")
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    ensure_dirs(dataset_root)

    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(PROMPTS)

    grand_images = grand_nonempty = grand_boxes = 0
    for split in ["train", "val", "test"]:
        images, nonempty, boxes = process_split(
            model=model,
            dataset_root=dataset_root,
            split=split,
            conf=args.conf,
            iou=args.iou,
            skip_empty=args.skip_empty,
        )
        grand_images += images
        grand_nonempty += nonempty
        grand_boxes += boxes
        print(f"{split}: images={images}, labeled_images={nonempty}, boxes={boxes}")

    print("Auto-label bootstrap complete")
    print(f"total images={grand_images}, labeled_images={grand_nonempty}, boxes={grand_boxes}")
    if grand_nonempty == 0:
        print("No detections found. Try lower conf: --conf 0.03 and verify logos are clearly visible.")


if __name__ == "__main__":
    main()
