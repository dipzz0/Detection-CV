<div align="center">

# 📦 Object Detection — YOLOv8 Nano (MS COCO)

**Real-time 80-class object detection and automated color-coded visualization using Ultralytics YOLOv8.**

[![Open In Colab](https://img.shields.io/badge/Open_In_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/object-detection/Object-detection.ipynb)
![Model](https://img.shields.io/badge/Model-YOLOv8_Nano-8b5cf6?style=for-the-badge&logo=ultralytics&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-MS_COCO_80_Classes-ec4899?style=for-the-badge)

[← Back to Detection-CV Home](../README.md)

</div>

---

## 🌟 Overview

This module runs **Ultralytics YOLOv8 Nano (`yolov8n.pt`)** trained on all **80 MS COCO categories** (people, vehicles, animals, traffic signs, electronics, and household items), automatically plotting color-coded bounding boxes, class labels, and confidence scores via `results[0].plot()`.

---

## 🔄 Detection Pipeline

```mermaid
flowchart TD
    A["Input Image (Colab Upload)"] --> B["cv2.imread() Decode"]
    B --> C["YOLO('yolov8n.pt') Inference"]
    C --> D["PAN-FPN Backbone + Anchor-Free Head"]
    D --> E["80-Class Probabilities + NMS Filtering"]
    E --> F["results[0].plot() Color-Coded Overlay"]
    F --> G["Display Annotated Frame via cv2_imshow()"]
```

---

## 🚀 How to Run

### Google Colab (Recommended)
1. Click **Open In Colab** above to open [`Object-detection.ipynb`](Object-detection.ipynb).
2. Run the cell to install `ultralytics` and download `yolov8n.pt`.
3. Upload any street, office, or indoor photo for instant multi-class annotation.

### Local Machine
```bash
git clone https://github.com/dipzz0/Detection-CV.git
cd Detection-CV/object-detection
pip install -r requirements.txt
python Object-detection.py
```
> **Note:** Replace `cv2_imshow(output)` with `cv2.imshow("Detections", output)` and `cv2.waitKey(0)` for local desktop display.
