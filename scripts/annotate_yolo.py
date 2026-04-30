import argparse
from pathlib import Path
from typing import List, Tuple

import cv2

BRANDS = ["bkash", "nagad", "cellfin", "telecash", "upay", "rocket"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
BOX_COLOR = (0, 255, 0)
ACTIVE_BOX_COLOR = (0, 200, 255)
TEXT_COLOR = (255, 255, 255)


def list_images(image_dir: Path) -> List[Path]:
    return sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])


def clip_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    xa, xb = sorted((x1, x2))
    ya, yb = sorted((y1, y2))
    xa = max(0, min(xa, w - 1))
    xb = max(0, min(xb, w - 1))
    ya = max(0, min(ya, h - 1))
    yb = max(0, min(yb, h - 1))
    return xa, ya, xb, yb


def xyxy_to_yolo(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[float, float, float, float]:
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)
    xc = (x1 + x2) / 2.0 / float(w)
    yc = (y1 + y2) / 2.0 / float(h)
    return xc, yc, bw, bh


def yolo_to_xyxy(xc: float, yc: float, bw: float, bh: float, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = int((xc - bw / 2.0) * w)
    y1 = int((yc - bh / 2.0) * h)
    x2 = int((xc + bw / 2.0) * w)
    y2 = int((yc + bh / 2.0) * h)
    return clip_box(x1, y1, x2, y2, w, h)


def parse_labels(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    rows: List[Tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return rows
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return rows
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            rows.append((cls_id, xc, yc, bw, bh))
        except ValueError:
            continue
    return rows


def load_boxes(label_path: Path, w: int, h: int) -> List[Tuple[int, int, int, int, int]]:
    items = []
    for cls_id, xc, yc, bw, bh in parse_labels(label_path):
        x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, w, h)
        if x2 > x1 and y2 > y1:
            items.append((cls_id, x1, y1, x2, y2))
    return items


def save_boxes(label_path: Path, boxes: List[Tuple[int, int, int, int, int]], w: int, h: int) -> None:
    lines = []
    for cls_id, x1, y1, x2, y2 in boxes:
        xc, yc, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text("\n".join(lines), encoding="utf-8")


def draw_ui(
    img,
    boxes,
    img_name,
    idx,
    total,
    active_class,
    drawing=False,
    start_pt=None,
    end_pt=None,
):
    canvas = img.copy()

    for i, (cls_id, x1, y1, x2, y2) in enumerate(boxes):
        name = BRANDS[cls_id] if 0 <= cls_id < len(BRANDS) else str(cls_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.putText(
            canvas,
            f"{i + 1}:{name}",
            (x1, max(16, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            BOX_COLOR,
            2,
        )

    if drawing and start_pt and end_pt:
        cv2.rectangle(canvas, start_pt, end_pt, ACTIVE_BOX_COLOR, 2)

    lines = [
        f"[{idx + 1}/{total}] {img_name}",
        f"Active class: {active_class} ({BRANDS[active_class]}) | Keys 0-5: class",
        "Mouse drag: draw box | u:undo | r:remove all | s:save",
        "n:next | p:prev | q/esc:quit",
    ]
    y = 24
    for line in lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT_COLOR, 2)
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1)
        y += 26
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual YOLO bbox annotation tool")
    parser.add_argument("--dataset", default="datasets/mfs")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    args = parser.parse_args()

    dataset = Path(args.dataset)
    image_dir = dataset / "images" / args.split
    label_dir = dataset / "labels" / args.split
    label_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(image_dir)
    if not images:
        print(f"No images found in {image_dir}")
        return

    win = "YOLO Annotator"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    idx = 0
    active_class = 0

    while True:
        img_path = images[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            idx = (idx + 1) % len(images)
            continue

        h, w = img.shape[:2]
        label_path = label_dir / f"{img_path.stem}.txt"
        boxes = load_boxes(label_path, w, h)
        dirty = False

        drawing = False
        drag_start = [0, 0]
        drag_end = [0, 0]

        def on_mouse(event, x, y, _flags, _param):
            nonlocal drawing, drag_start, drag_end, boxes, dirty
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                drag_start = [x, y]
                drag_end = [x, y]
            elif event == cv2.EVENT_MOUSEMOVE and drawing:
                drag_end = [x, y]
            elif event == cv2.EVENT_LBUTTONUP and drawing:
                drawing = False
                drag_end = [x, y]
                x1, y1, x2, y2 = clip_box(drag_start[0], drag_start[1], drag_end[0], drag_end[1], w, h)
                if (x2 - x1) > 1 and (y2 - y1) > 1:
                    boxes.append((active_class, x1, y1, x2, y2))
                    dirty = True

        cv2.setMouseCallback(win, on_mouse)

        while True:
            vis = draw_ui(
                img,
                boxes,
                img_path.name,
                idx,
                len(images),
                active_class,
                drawing=drawing,
                start_pt=tuple(drag_start),
                end_pt=tuple(drag_end),
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(20) & 0xFF

            if key == 255:
                continue

            if ord("0") <= key <= ord("5"):
                active_class = key - ord("0")
                continue

            if key == ord("u"):
                if boxes:
                    boxes.pop()
                    dirty = True
                continue

            if key == ord("r"):
                boxes.clear()
                dirty = True
                continue

            if key == ord("s"):
                save_boxes(label_path, boxes, w, h)
                dirty = False
                print(f"Saved {len(boxes)} box(es): {label_path}")
                continue

            if key in (ord("n"), ord("p"), ord("q"), 27):
                if dirty:
                    save_boxes(label_path, boxes, w, h)
                    print(f"Auto-saved {len(boxes)} box(es): {label_path}")

                if key == ord("n"):
                    idx = (idx + 1) % len(images)
                elif key == ord("p"):
                    idx = (idx - 1) % len(images)
                else:
                    cv2.destroyAllWindows()
                    return
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
