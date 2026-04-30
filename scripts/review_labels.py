import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

BRANDS = ["bkash", "nagad", "cellfin", "telecash", "upay", "rocket"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (255, 0, 255),
    1: (0, 140, 255),
    2: (0, 255, 255),
    3: (0, 255, 0),
    4: (255, 0, 0),
    5: (255, 255, 0),
}


def list_images(image_dir: Path) -> List[Path]:
    return sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])


def yolo_to_xyxy(xc: float, yc: float, bw: float, bh: float, w: int, h: int):
    x1 = int((xc - bw / 2.0) * w)
    y1 = int((yc - bh / 2.0) * h)
    x2 = int((xc + bw / 2.0) * w)
    y2 = int((yc + bh / 2.0) * h)
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return x1, y1, x2, y2


def parse_labels(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    rows = []
    if not label_path.exists():
        return rows

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return rows

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            rows.append((cls_id, xc, yc, bw, bh))
        except ValueError:
            continue

    return rows


def draw_overlay(img, labels):
    out = img.copy()
    h, w = out.shape[:2]
    for cls_id, xc, yc, bw, bh in labels:
        x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, w, h)
        color = COLORS.get(cls_id, (255, 255, 255))
        name = BRANDS[cls_id] if 0 <= cls_id < len(BRANDS) else str(cls_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, name, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out


def help_text() -> List[str]:
    return [
        "Keys: n/d/right=next | p/a/left=prev | x=delete label | k=keep(empty label file) | q/esc=quit",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick YOLO label review visualizer")
    parser.add_argument("--dataset", default="datasets/mfs")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--max-width", type=int, default=1400)
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    image_dir = dataset_root / "images" / args.split
    label_dir = dataset_root / "labels" / args.split
    label_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(image_dir)
    if not images:
        print(f"No images found in {image_dir}")
        return

    idx = 0
    win = "YOLO Label Review"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        img_path = images[idx]
        label_path = label_dir / f"{img_path.stem}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            idx = (idx + 1) % len(images)
            continue

        labels = parse_labels(label_path)
        vis = draw_overlay(img, labels)

        h, w = vis.shape[:2]
        if w > args.max_width:
            scale = args.max_width / float(w)
            vis = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        footer_lines = [
            f"[{idx + 1}/{len(images)}] {img_path.name}",
            f"Label file: {'exists' if label_path.exists() else 'missing'} | boxes: {len(labels)}",
        ] + help_text()

        y = 24
        for line in footer_lines:
            cv2.putText(vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
            cv2.putText(vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (10, 10, 10), 1)
            y += 26

        cv2.imshow(win, vis)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), 27):
            break
        if key in (ord("n"), ord("d"), 83):
            idx = (idx + 1) % len(images)
            continue
        if key in (ord("p"), ord("a"), 81):
            idx = (idx - 1) % len(images)
            continue
        if key == ord("x"):
            if label_path.exists():
                label_path.unlink()
                print(f"Deleted label: {label_path}")
            idx = (idx + 1) % len(images)
            continue
        if key == ord("k"):
            if not label_path.exists():
                label_path.write_text("", encoding="utf-8")
                print(f"Created empty label: {label_path}")
            idx = (idx + 1) % len(images)
            continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
