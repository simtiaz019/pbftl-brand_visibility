# Bangladesh MFS Brand Visibility Detection

This project detects MFS brand visibility in Bangladesh shop images for:
- bkash
- nagad
- cellfin
- telecash
- upay
- rocket

## What is implemented
- Immediate inference with **YOLO-World** (zero-shot, no labeling required).
- Higher-accuracy custom training pipeline with **YOLOv8** (requires labeled bounding boxes).
- Streamlit web app to upload an image and get:
  - Annotated detections
  - Brand-wise counts and visibility area ratio
  - Visibility score
  - JSON output

## Project structure
- `webapp.py`: Streamlit UI
- `app/detector.py`: Detection + analysis engine
- `scripts/prepare_dataset.py`: split your uploaded images into train/val/test
- `scripts/train_yolo.py`: train custom YOLO model when labels are ready
- `scripts/batch_analyze.py`: run analysis on all images in a folder

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 1) Prepare dataset split from your uploaded images
```powershell
python scripts/prepare_dataset.py
```

This creates:
- `datasets/mfs/images/train`
- `datasets/mfs/images/val`
- `datasets/mfs/images/test`

## 2) Annotate for maximum accuracy (required for custom YOLO)
Use the built-in manual annotation tool to draw/correct bounding boxes:

```powershell
python scripts/annotate_yolo.py --dataset datasets/mfs --split train
python scripts/annotate_yolo.py --dataset datasets/mfs --split val
python scripts/annotate_yolo.py --dataset datasets/mfs --split test
```

Keyboard controls:
- `0` to `5` set active class id
- `mouse drag` draw a new bounding box
- `u` undo last box
- `r` remove all boxes for current image
- `s` save labels for current image
- `n` next image
- `p` previous image
- `q` or `Esc` quit

Labels are saved as YOLO `.txt` files in:
- `datasets/mfs/labels/train`
- `datasets/mfs/labels/val`
- `datasets/mfs/labels/test`

Class IDs:
- `0 bkash`
- `1 nagad`
- `2 cellfin`
- `3 telecash`
- `4 upay`
- `5 rocket`

YOLO label format per line:
`class_id x_center y_center width height` (normalized to image size)

## 3) Train custom model
```powershell
python scripts/train_yolo.py --dataset datasets/mfs --model yolov8m.pt --epochs 120 --imgsz 960 --batch 8
```

Best model path will be similar to:
- `outputs/train/mfs_brand_detector/weights/best.pt`

Copy to:
- `models/best.pt`

## 4) Run web app
```powershell
streamlit run webapp.py
```

If `models/best.pt` exists, app uses custom model; otherwise it uses YOLO-World.

## 5) Batch analyze all shop images
```powershell
python scripts/batch_analyze.py --input Assets/ShopImage --output outputs/inference
```

Outputs:
- Annotated images in `outputs/inference`
- JSON report: `outputs/inference/analysis.json`

## Accuracy notes
- With only 40 images, fully supervised training may overfit. For maximum correct results:
  - Add more shop photos from different lighting/angles/distances.
  - Carefully annotate all visible logos/signage.
  - Keep class balance across all six brands.
  - Train with `yolov8m` or `yolov8l`, tune confidence threshold in app.
