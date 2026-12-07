<div align="center">

# 👤 Face Detection — RetinaFace

**High-precision, multi-scale human face localization powered by RetinaFace FPN and OpenCV.**

[![Open In Colab](https://img.shields.io/badge/Open_In_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/face-detection/Face-detection.ipynb)
![Model](https://img.shields.io/badge/Model-RetinaFace_SOTA-10b981?style=for-the-badge)
![Vision](https://img.shields.io/badge/Vision-OpenCV_4.x-5c8cb8?style=for-the-badge&logo=opencv&logoColor=white)

[← Back to Detection-CV Home](../README.md)

</div>

---

## 🌟 Overview

This module uses **RetinaFace**, a single-stage multi-task deep neural network with a Feature Pyramid Network (FPN) backbone. Unlike classical Haar cascades or HOG detectors, RetinaFace maintains high accuracy across tiny distant faces, tilted angles, lighting variations, and partial occlusions (masks, hats, sunglasses).

---

## 🔄 Detection Pipeline

```mermaid
flowchart TD
    A["Input Image (Colab files.upload)"] --> B["Decode with OpenCV cv2.imread()"]
    B --> C["RetinaFace.detect_faces(img)"]
    C --> D["FPN Multi-Scale Feature Extraction"]
    D --> E["Bounding Box Regression + Landmarks"]
    E --> F["Extract facial_area: x1, y1, x2, y2"]
    F --> G["Draw Green Boxes via cv2.rectangle()"]
    G --> H["Display Annotated Output via cv2_imshow()"]
```

---

## 🚀 How to Run

### Google Colab (Recommended)
1. Click the **Open In Colab** badge above to launch [`Face-detection.ipynb`](Face-detection.ipynb).
2. Run the cell to install `retina-face` and `opencv-python-headless`.
3. Upload any image when prompted — every detected face is highlighted with a green bounding box.

### Local Machine
```bash
git clone https://github.com/dipzz0/Detection-CV.git
cd Detection-CV/face-detection
pip install -r requirements.txt
python Face-detection.py
```
> **Note:** For local desktop execution, replace `cv2_imshow(img)` with `cv2.imshow("Faces", img)` and `cv2.waitKey(0)`.
