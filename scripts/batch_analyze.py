import argparse
import json
from pathlib import Path

import cv2

from app.detector import MFSVisibilityAnalyzer


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze all images in a folder for MFS brand visibility")
    parser.add_argument("--input", default="Assets/ShopImage")
    parser.add_argument("--output", default="outputs/inference")
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.model if Path(args.model).exists() else None
    analyzer = MFSVisibilityAnalyzer(model_path=model_path, confidence_threshold=args.conf, iou_threshold=args.iou)

    image_paths = [
        p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]

    all_results = []

    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue

        result = analyzer.analyze_image(img)
        annotated = result["annotated_image_bgr"]

        out_img = output_dir / f"annotated_{p.stem}.jpg"
        cv2.imwrite(str(out_img), annotated)

        row = {
            "file": p.name,
            "model_type": result["model_type"],
            "summary": result["summary"],
            "detections": result["detections"],
            "annotated_image": str(out_img),
        }
        all_results.append(row)

    with (output_dir / "analysis.json").open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"Analyzed {len(all_results)} images. Results at {output_dir}")


if __name__ == "__main__":
    main()
