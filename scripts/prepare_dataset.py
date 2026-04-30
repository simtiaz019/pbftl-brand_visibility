import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    src = Path("Assets/ShopImage")
    dst = Path("datasets/mfs/images")

    train_dir = dst / "train"
    val_dir = dst / "val"
    test_dir = dst / "test"

    for d in [train_dir, val_dir, test_dir]:
        d.mkdir(parents=True, exist_ok=True)

    images = [p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    random.seed(42)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * 0.7)
    n_val = int(n * 0.2)

    split_map = {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }

    for split, files in split_map.items():
        split_dir = dst / split
        for f in files:
            out = split_dir / f.name
            shutil.copy2(f, out)

    print(f"Prepared dataset with {n} images")
    print(f"train={len(split_map['train'])}, val={len(split_map['val'])}, test={len(split_map['test'])}")
    print("Next: annotate images with YOLO boxes under datasets/mfs/labels/{train,val,test}")


if __name__ == "__main__":
    main()
