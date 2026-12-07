<div align="center">

# 🚶 Pedestrian Detection — YOLOv8 Class-0 Filter

**Focused human pedestrian localization and labeling using Ultralytics YOLOv8 Nano filtered to MS COCO Class `0` (`person`).**

[![Open In Colab](https://img.shields.io/badge/Open_In_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/pedestrian-detection/Pedestrian-detection.ipynb)
![Model](https://img.shields.io/badge/Model-YOLOv8_Nano-f59e0b?style=for-the-badge&logo=ultralytics&logoColor=white)
![Filter](https://img.shields.io/badge/Filter-Class_0_Person-3b82f6?style=for-the-badge)

[← Back to Detection-CV Home](../README.md)

</div>

---

## 🌟 Overview

This module uses **Ultralytics YOLOv8 Nano (`yolov8n.pt`)** combined with PIL RGB-to-OpenCV BGR conversion and strict class filtering (`int(box.cls[0]) == 0`) to detect only human pedestrians while discarding non-human background detections such as cars, traffic lights, or street clutter.

---

## 🔄 Pedestrian Filtering Pipeline

```mermaid
flowchart TD
    A["Input Image (Colab Upload)"] --> B["PIL Image.open().convert('RGB')"]
    B --> C["NumPy Array + cv2.cvtColor(RGB2BGR)"]
    C --> D["YOLO('yolov8n.pt') Inference"]
    D --> E{"int(box.cls[0]) == 0 (Person)?"}
    E -- "Yes" --> F["Draw Green Box + 'Person' Label"]
    E -- "No" --> G["Discard Non-Person Box"]
    F --> H["Display Annotated Frame via cv2_imshow()"]
```

---

## 🚀 How to Run

### Google Colab (Recommended)
1. Click **Open In Colab** above to open [`Pedestrian-detection.ipynb`](Pedestrian-detection.ipynb).
2. Run the cell to install `ultralytics`, `opencv-python-headless`, and `pillow`.
3. Upload any street, crosswalk, or crowd image to isolate and highlight pedestrians.

### Local Machine
```bash
git clone https://github.com/dipzz0/Detection-CV.git
cd Detection-CV/pedestrian-detection
pip install -r requirements.txt
python Pedestrian-detection.py
```
> **Note:** Replace `cv2_imshow(img)` with `cv2.imshow("Pedestrians", img)` and `cv2.waitKey(0)` for local desktop display.
