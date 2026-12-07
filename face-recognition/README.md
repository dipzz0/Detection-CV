<div align="center">

# 🔍 Face Recognition — dlib 128D ResNet

**Identity verification and face matching using 128-dimensional deep metric embeddings (`face_recognition` + `dlib`).**

[![Open In Colab](https://img.shields.io/badge/Open_In_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/face-recognition/Face-recognition.ipynb)
![Model](https://img.shields.io/badge/Model-dlib_128D_ResNet-06b6d4?style=for-the-badge)
![Threshold](https://img.shields.io/badge/Threshold-Distance_%3C0.40-10b981?style=for-the-badge)

[← Back to Detection-CV Home](../README.md)

</div>

---

## 🌟 Overview

This module compares a **Known Reference Image** against a **Test Query Image** by mapping each face into a 128-dimensional embedding vector via `dlib`'s ResNet-34 encoder and computing the Euclidean distance between them (`distance < 0.40` → **Matched**, otherwise **Unknown**).

---

## 🔄 Verification Pipeline

```mermaid
flowchart TD
    A["Known Reference Image"] --> B["face_encodings() -> 128D Vector u"]
    C["Test Query Image"] --> D["face_encodings() -> 128D Vector v"]
    B --> E["Compute Euclidean Distance D(u, v)"]
    D --> E
    E --> F{"Is D < 0.40?"}
    F -- "Yes" --> G["Label: Matched"]
    F -- "No" --> H["Label: Unknown"]
    G --> I["face_locations() + cv2.rectangle() + cv2.putText()"]
    H --> I
    I --> J["Render Annotated Output via cv2_imshow()"]
```

---

## 📐 Distance Formula

$$D(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_{i=1}^{128} (u_i - v_i)^2}$$

- **$D(\mathbf{u}, \mathbf{v}) < 0.40$:** High-confidence identity match (`Matched`)
- **$D(\mathbf{u}, \mathbf{v}) \ge 0.40$:** Different individual (`Unknown`)

---

## 🚀 How to Run

### Google Colab (Recommended)
1. Click **Open In Colab** above to open [`Face-recognition.ipynb`](Face-recognition.ipynb).
2. Run the cell to install `face_recognition` and `opencv-python-headless`.
3. Upload a **Known Reference Image**, then upload a **Test Query Image** — the console prints `Face Distance` and renders the labeled image.

### Local Machine
```bash
git clone https://github.com/dipzz0/Detection-CV.git
cd Detection-CV/face-recognition
pip install -r requirements.txt
python Face-recognition.py
```
> **Note:** Replace `cv2_imshow(img)` with `cv2.imshow("Recognition", img)` and `cv2.waitKey(0)` for local desktop display.
