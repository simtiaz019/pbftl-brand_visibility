import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

BRANDS = ["bkash", "nagad", "cellfin", "telecash", "upay", "rocket"]


def build_data_yaml(dataset_root: Path, output_file: Path) -> None:
    data = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(BRANDS)},
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def validate_label_files(dataset_root: Path) -> None:
    required_dirs = [
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
        dataset_root / "labels" / "test",
    ]

    missing_dirs = [d for d in required_dirs if not d.exists()]
    if missing_dirs:
        for d in missing_dirs:
            d.mkdir(parents=True, exist_ok=True)
        missing = "\n".join(str(x) for x in missing_dirs)
        raise FileNotFoundError(
            "Missing label directories were created, but no labels exist yet.\n"
            f"Created:\n{missing}\n\n"
            "Next step options:\n"
            "1) Manual annotation (best accuracy)\n"
            "2) Bootstrap auto labels: python scripts/bootstrap_autolabel.py --dataset datasets/mfs\n"
        )

    found = list((dataset_root / "labels").rglob("*.txt"))
    if not found:
        raise RuntimeError(
            "No YOLO label .txt files found.\n"
            "Run: python scripts/bootstrap_autolabel.py --dataset datasets/mfs\n"
            "Then review labels and train again."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO model for Bangladesh MFS brand visibility")
    parser.add_argument("--dataset", default="datasets/mfs", help="Dataset root path")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--model", default="yolov8m.pt", help="Base model")
    parser.add_argument("--project", default="outputs/train")
    parser.add_argument("--name", default="mfs_brand_detector")
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    data_yaml = dataset_root / "mfs_data.yaml"

    validate_label_files(dataset_root)
    build_data_yaml(dataset_root, data_yaml)

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        degrees=8.0,
        scale=0.35,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        copy_paste=0.1,
        mosaic=1.0,
        mixup=0.2,
        patience=30,
    )


if __name__ == "__main__":
    main()
