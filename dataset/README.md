# Ambulance Dataset — Collection & Training Guide

## 1. Collect Images

Aim for **100–200 images** of ambulances in traffic, from various angles.

**Free sources:**
- [Roboflow Universe](https://universe.roboflow.com/) — search "ambulance"
- Google Images (filter: "License for reuse")
- [Kaggle Datasets](https://www.kaggle.com/datasets) — search "ambulance vehicle"
- Your own dashcam footage

**Tips:**
- Include day + night shots
- Include different ambulance colors (white, yellow, red)
- Include partially occluded ambulances
- Aim for ~70% train / 30% val split

---

## 2. Label Images with LabelImg

### Install LabelImg
```bash
pip install labelImg
labelImg
```

### Labeling steps
1. Open LabelImg → **File → Open Dir** → select `dataset/images/train/`
2. Set save format to **YOLO** (View → Auto Save Mode ON)
3. Set default save dir to `dataset/labels/train/`
4. Draw bounding boxes around **every ambulance**, label as `ambulance`
5. Repeat for `images/val/` → save labels to `labels/val/`

---

## 3. Folder Structure After Labeling

```
dataset/
├── data.yaml
├── images/
│   ├── train/   ← .jpg / .png files
│   └── val/
└── labels/
    ├── train/   ← .txt files (one per image, YOLO format)
    └── val/
```

**Each .txt label file format (one box per line):**
```
<class_id> <cx> <cy> <w> <h>
```
All values normalized 0–1. `class_id` for ambulance = `0`.

**Example label line:**
```
0 0.512 0.438 0.312 0.254
```

---

## 4. Train the Model

From the `traffic-ai/` directory:

```bash
# Train for 50 epochs (increase to 100 for better accuracy)
yolo task=detect mode=train \
    model=yolov8n.pt \
    data=dataset/data.yaml \
    epochs=50 \
    imgsz=640 \
    batch=16 \
    name=ambulance_run \
    project=runs/detect
```

**After training, copy the best weights:**
```bash
copy runs\detect\ambulance_run\weights\best.pt models\ambulance_model.pt
```

---

## 5. Verify Training Results

```bash
yolo task=detect mode=val \
    model=models/ambulance_model.pt \
    data=dataset/data.yaml
```

Look for:
- **mAP50 > 0.70** — acceptable
- **mAP50 > 0.85** — good
- **mAP50 > 0.90** — excellent

---

## 6. Quick Start Without Custom Training

The system works without `ambulance_model.pt`. The base `yolov8n.pt`
model (trained on COCO) does not include an "ambulance" class by default,
but many fine-tuned COCO models label ambulances as "truck" or "car".

For the hackathon demo, you can:
1. Use Roboflow's pre-trained ambulance model (offline export)
2. Use any YOLOv8 `.pt` file fine-tuned on ambulance data
3. Use the siren detection as backup (`ENABLE_SIREN=1`)
