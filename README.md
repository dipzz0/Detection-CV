<div align="center">

# 👁️ Detection-CV — Unified Computer Vision Suite

**A unified 4-in-1 Computer Vision repository bringing together [`Face-detectionCV`](Face-detectionCV/), [`Face-recognitionCV`](Face-recognitionCV/), [`Object-detectionCV`](Object-detectionCV/), and [`Pedestrian-detectionCV`](Pedestrian-detectionCV/) — complete with each project's original notebooks, scripts, banner visuals, and documentation.**

![Suite](https://img.shields.io/badge/Projects-4_CV_Repositories-38bdf8?style=for-the-badge)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8_Nano-8b5cf6?style=for-the-badge&logo=ultralytics&logoColor=white)
![RetinaFace](https://img.shields.io/badge/Model-RetinaFace_FPN-10b981?style=for-the-badge)
![dlib](https://img.shields.io/badge/Embedding-dlib_128D_ResNet-06b6d4?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV_4.x-5c8cb8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)

</div>

---

## 📑 Table of Contents

| No. | Section | What You'll Learn | Quick Jump |
| :-: | :--- | :--- | :-: |
| 1 | **Project Overview** | Vision, why all 4 CV repositories are combined here, and use cases | [Jump →](#-project-overview) |
| 2 | **Included CV Repositories** | Side-by-side matrix of all 4 projects with 1-Click Colab launch links | [Jump →](#-included-cv-repositories) |
| 3 | **System Architecture** | End-to-end pipeline connecting image input to all 4 deep learning engines | [Jump →](#-system-architecture) |
| 4 | **Complete Tech Stack** | Compact breakdown of models, frameworks, vision libraries, and runtimes | [Jump →](#-complete-tech-stack) |
| 5 | **Module Deep Dives** | Detailed architecture, original banners, math/logic, and COCO classes per project | [Jump →](#-module-deep-dives) |
| 6 | **Quick Start Guide** | How to run any project in Google Colab or locally on your machine | [Jump →](#-quick-start-guide) |
| 7 | **Repository Structure** | Complete directory tree preserving all 4 original project folders | [Jump →](#-repository-structure) |
| 8 | **Troubleshooting & FAQ** | Fixes for `cv2_imshow`, `dlib` install, empty encodings, and Colab GPU | [Jump →](#-troubleshooting--faq) |
| 9 | **License** | MIT License and upstream model weights notice | [Jump →](#-license) |

---

## 🌟 Project Overview

**Detection-CV** combines four complete Computer Vision projects into one unified repository — keeping each project's original structure, naming, headings, notebooks, scripts, and banner assets intact inside its own directory.

### Why Combine All 4 Repositories?

- **Single Hub for All Vision Tasks:** Browse **Face Detection**, **Face Recognition**, **Object Detection**, and **Pedestrian Detection** in one clean workspace instead of switching across four repositories.
- **Preserves Every Original Project:** Each folder (`Face-detectionCV/`, `Face-recognitionCV/`, `Object-detectionCV/`, `Pedestrian-detectionCV/`) keeps its original `.ipynb` notebook, `.py` script, `assets/banner.svg`, and project `README.md`.
- **1-Click Google Colab Ready:** Every module includes an interactive Colab workflow (`google.colab.files.upload()` + `cv2_imshow()`) that runs out of the box with zero local GPU setup.
- **Production-Grade Open Models:** Spans **RetinaFace FPN** (multi-scale face localization), **dlib ResNet-34 128D** (metric face verification), and **Ultralytics YOLOv8 Nano** (80-class COCO detection & Class-0 pedestrian filtering).

> [!TIP]
> **Ideal For:** Computer Vision portfolios, rapid Colab prototyping, classroom/team sharing, and combining multi-stage vision workflows (e.g., face detection → identity matching, or object detection → pedestrian analytics).

---

## 🧩 Included CV Repositories

| # | Repository Folder | Model / Backbone | Core Logic / Filter | Notebook | Docs |
| :-: | :--- | :--- | :--- | :-: | :-: |
| 1 | [`Face-detectionCV/`](Face-detectionCV/) | `RetinaFace` (FPN) | Extracts `facial_area` `[x1, y1, x2, y2]` bounding boxes | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/Face-detectionCV/Face-detection.ipynb) | [README](Face-detectionCV/README.md) |
| 2 | [`Face-recognitionCV/`](Face-recognitionCV/) | `face_recognition` (`dlib` ResNet-34) | 128D Euclidean distance `< 0.40` (`Matched` vs `Unknown`) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/Face-recognitionCV/Face-recognition.ipynb) | [README](Face-recognitionCV/README.md) |
| 3 | [`Object-detectionCV/`](Object-detectionCV/) | `Ultralytics YOLOv8n` (`yolov8n.pt`) | 80 MS COCO classes + `results[0].plot()` rendering | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/Object-detectionCV/Object-detection.ipynb) | [README](Object-detectionCV/README.md) |
| 4 | [`Pedestrian-detectionCV/`](Pedestrian-detectionCV/) | `Ultralytics YOLOv8n` (`yolov8n.pt`) | Filters `int(box.cls[0]) == 0` (`person`) + `"Person"` label | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/Pedestrian-detectionCV/Pedestrian-detection.ipynb) | [README](Pedestrian-detectionCV/README.md) |

---

## 📐 System Architecture

```mermaid
flowchart TD
    Input["Input Image (Colab files.upload or Local Path)"] --> Decode["Image Decode & Color Prep (OpenCV BGR / PIL RGB)"]

    Decode --> M1["1. Face-detectionCV (RetinaFace FPN)"]
    Decode --> M2["2. Face-recognitionCV (dlib 128D ResNet)"]
    Decode --> M3["3. Object-detectionCV (YOLOv8n MS COCO)"]
    Decode --> M4["4. Pedestrian-detectionCV (YOLOv8n Class-0)"]

    M1 --> O1["Extract facial_area [x1, y1, x2, y2] -> Green Boxes"]
    M2 --> O2["Euclidean Distance D(u, v) < 0.40 -> Matched / Unknown"]
    M3 --> O3["80-Class NMS + results[0].plot() Color Boxes"]
    M4 --> O4["Filter box.cls == 0 (Person) -> 'Person' Boxes"]

    O1 --> Out["Display Annotated Image (cv2_imshow / cv2.imshow)"]
    O2 --> Out
    O3 --> Out
    O4 --> Out
```

---

## 🧱 Complete Tech Stack

| Layer | Technology / Library | Used In | Role |
| :--- | :--- | :--- | :--- |
| **Face Detector** | `retina-face` (TensorFlow / Keras) | `Face-detectionCV` | Single-stage FPN multi-scale face & landmark localization |
| **Face Embeddings** | `face_recognition` + `dlib` (ResNet-34) | `Face-recognitionCV` | Maps faces into 128D Euclidean embedding vectors |
| **Object & Pedestrian** | `ultralytics` (`YOLOv8n` + PyTorch) | `Object-detectionCV`, `Pedestrian-detectionCV` | Anchor-free 80-class COCO detection & NMS filtering |
| **Vision & Rendering** | `opencv-python-headless` (`cv2`) | All 4 projects | Image decoding, BGR conversion, boxes, and text labels |
| **Image & Array I/O** | `Pillow (PIL)` + `NumPy` | `Pedestrian-detectionCV`, `Face-recognitionCV` | RGB image loading and fast matrix conversion |
| **Cloud Runtime** | Google Colab (T4 GPU) + `google.colab` | All `.ipynb` notebooks | Interactive file upload (`files.upload`) & `cv2_imshow` |

---

## 🔬 Module Deep Dives

### 1. Face-detectionCV

<p align="center">
  <img src="Face-detectionCV/assets/banner.svg" alt="Face-detectionCV Banner" width="100%">
</p>

Uses **RetinaFace**, a single-stage multi-task neural network powered by a Feature Pyramid Network (FPN) to accurately detect faces across extreme scales, angles, and occlusions (masks, hats, sunglasses).

- **Pipeline:** `cv2.imread()` → `RetinaFace.detect_faces(img)` → iterate dictionary values → unpack `face["facial_area"]` (`x1, y1, x2, y2`) → `cv2.rectangle(..., (0, 255, 0), 2)` → `cv2_imshow(img)`.
- **Folder:** [`Face-detectionCV/`](Face-detectionCV/) · **Full Guide:** [`Face-detectionCV/README.md`](Face-detectionCV/README.md)

---

### 2. Face-recognitionCV

<p align="center">
  <img src="Face-recognitionCV/assets/banner.svg" alt="Face-recognitionCV Banner" width="100%">
</p>

Performs 1-to-1 biometric identity matching between a **Known Reference Image** and a **Test Query Image** using `dlib`'s deep metric ResNet-34 encoder.

- **Mathematical Intuition:** Given reference encoding $\mathbf{u} \in \mathbb{R}^{128}$ and query encoding $\mathbf{v} \in \mathbb{R}^{128}$:

$$D(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_{i=1}^{128} (u_i - v_i)^2}$$

| Distance Threshold | Decision Label | Meaning |
| :---: | :---: | :--- |
| $D(\mathbf{u}, \mathbf{v}) < 0.40$ | **`Matched`** | Strong confidence that both faces belong to the same person |
| $D(\mathbf{u}, \mathbf{v}) \ge 0.40$ | **`Unknown`** | Identities do not match under strict thresholding |

- **Folder:** [`Face-recognitionCV/`](Face-recognitionCV/) · **Full Guide:** [`Face-recognitionCV/README.md`](Face-recognitionCV/README.md)

---

### 3. Object-detectionCV

<p align="center">
  <img src="Object-detectionCV/assets/banner.svg" alt="Object-detectionCV Banner" width="100%">
</p>

Runs **Ultralytics YOLOv8 Nano (`yolov8n.pt`)** pre-trained on all **80 classes of MS COCO**, detecting multiple simultaneous categories and plotting color-coded bounding boxes and confidence percentages via `results[0].plot()`.

| COCO Category Group | Example Detected Classes |
| :--- | :--- |
| **People & Accessories** | `person`, `backpack`, `umbrella`, `handbag`, `tie`, `suitcase` |
| **Vehicles & Transport** | `bicycle`, `car`, `motorcycle`, `airplane`, `bus`, `train`, `truck`, `boat` |
| **Traffic & Outdoor** | `traffic light`, `fire hydrant`, `stop sign`, `parking meter`, `bench` |
| **Animals** | `bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe` |
| **Electronics & Office** | `tv`, `laptop`, `mouse`, `remote`, `keyboard`, `cell phone`, `book`, `clock` |
| **Food & Dining** | `bottle`, `wine glass`, `cup`, `fork`, `knife`, `spoon`, `bowl`, `banana`, `apple`, `pizza` |

- **Folder:** [`Object-detectionCV/`](Object-detectionCV/) · **Full Guide:** [`Object-detectionCV/README.md`](Object-detectionCV/README.md)

---

### 4. Pedestrian-detectionCV

<p align="center">
  <img src="Pedestrian-detectionCV/assets/banner.svg" alt="Pedestrian-detectionCV Banner" width="100%">
</p>

Specializes **YOLOv8 Nano (`yolov8n.pt`)** for **smart-city surveillance, crosswalk analytics, and ADAS pedestrian perception** by isolating MS COCO Class `0` (`person`) and filtering out all non-human objects.

- **Pipeline:** `Image.open().convert("RGB")` (PIL) → `np.array()` → `cv2.cvtColor(..., cv2.COLOR_RGB2BGR)` → `model(img)` → filter `int(box.cls[0]) == 0` → draw green bounding box + `"Person"` label → `cv2_imshow(img)`.
- **Folder:** [`Pedestrian-detectionCV/`](Pedestrian-detectionCV/) · **Full Guide:** [`Pedestrian-detectionCV/README.md`](Pedestrian-detectionCV/README.md)

---

## 🚀 Quick Start Guide

### Option A: Run in Google Colab (1-Click, Zero Setup)

1. Click any **Colab** badge in the [Included CV Repositories](#-included-cv-repositories) table above.
2. *(Optional for faster inference)* Select `Runtime → Change runtime type → T4 GPU`.
3. Run the notebook cell (`▶`) — required packages and pre-trained weights install automatically.
4. Upload an image when prompted (`files.upload()`) to view the annotated output instantly.

### Option B: Run Locally on Your Machine

1. **Clone the repository:**
   ```bash
   git clone https://github.com/dipzz0/Detection-CV.git
   cd Detection-CV
   ```
2. **Install dependencies (all projects or one project):**
   ```bash
   # Install dependencies for all 4 projects:
   pip install -r requirements.txt

   # Or enter a single project directory (example):
   cd Face-detectionCV
   pip install retina-face opencv-python
   ```
3. **Adapt Colab display calls for desktop:**
   - Replace `from google.colab import files` + `files.upload()` with a local image path (`image_name = "sample.jpg"`).
   - Replace `cv2_imshow(img)` with:
     ```python
     cv2.imshow("Result", img)
     cv2.waitKey(0)
     cv2.destroyAllWindows()
     ```

---

## 📁 Repository Structure

```text
Detection-CV/
├── README.md                              # Master documentation & project index
├── requirements.txt                       # Combined Python dependencies
├── .gitignore                             # Excludes weights, caches, and env files
├── LICENSE                                # MIT License
│
├── Face-detectionCV/
│   ├── assets/banner.svg                  # Original Face-detectionCV banner
│   ├── Face-detection.ipynb               # RetinaFace Colab notebook
│   ├── Face-detection.py                  # RetinaFace Python script
│   └── README.md                          # Original Face-detectionCV documentation
│
├── Face-recognitionCV/
│   ├── assets/banner.svg                  # Original Face-recognitionCV banner
│   ├── Face-recognition.ipynb             # dlib 128D Colab notebook
│   ├── Face-recognition.py                # dlib 128D Python script
│   └── README.md                          # Original Face-recognitionCV documentation
│
├── Object-detectionCV/
│   ├── assets/banner.svg                  # Original Object-detectionCV banner
│   ├── Object-detection.ipynb             # YOLOv8n MS COCO Colab notebook
│   ├── Object-detection.py                # YOLOv8n Python script
│   └── README.md                          # Original Object-detectionCV documentation
│
└── Pedestrian-detectionCV/
    ├── assets/banner.svg                  # Original Pedestrian-detectionCV banner
    ├── Pedestrian-detection.ipynb         # YOLOv8n Class-0 Colab notebook
    ├── Pedestrian-detection.py            # YOLOv8n Pedestrian Python script
    └── README.md                          # Original Pedestrian-detectionCV documentation
```

---

## 🔧 Troubleshooting & FAQ

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| **`ModuleNotFoundError: No module named 'google.colab'`** | Running the Colab `.py` script directly on a local PC. | Replace `files.upload()` with a local path and replace `cv2_imshow()` with `cv2.imshow()` + `cv2.waitKey(0)`. |
| **`IndexError: list index out of range` in Face-recognitionCV** | No face was detected in either the known or test image (`face_encodings(...)` returned `[]`). | Upload clearer, front-facing images with good lighting before re-running. |
| **`dlib` installation fails locally on Windows** | Missing CMake or C++ Build Tools required to compile `dlib`. | Install CMake + Visual Studio C++ Build Tools, or run `Face-recognition.ipynb` directly on Google Colab. |
| **No boxes drawn in Face-detectionCV** | `RetinaFace.detect_faces(img)` returned an empty tuple when zero faces were found. | Use an image with visible faces; the script guards with `isinstance(faces, dict)`. |
| **Slow inference on Colab CPU** | Runtime hardware accelerator is set to CPU. | Switch via `Runtime → Change runtime type → T4 GPU` before running. |

---

## 📄 License

This repository is licensed under the [MIT License](LICENSE).  
Pre-trained weights (`RetinaFace`, `dlib`, and `Ultralytics YOLOv8`) remain subject to their respective upstream licenses.
