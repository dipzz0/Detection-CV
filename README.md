<div align="center">

# 👁️ Detection-CV — Unified Computer Vision Suite

**A complete 4-in-1 Deep Learning Computer Vision monorepo combining Face Detection (RetinaFace), Face Recognition (dlib 128D ResNet), Multi-Class Object Detection (YOLOv8n), and Pedestrian Detection (YOLOv8 Class-0 Filter) — ready for 1-Click Google Colab and local Python execution.**

![Suite](https://img.shields.io/badge/Modules-4_CV_Projects-38bdf8?style=for-the-badge)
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
| 1 | **Project Overview** | Vision, why all 4 CV pipelines are unified, and real-world applications | [Jump →](#-project-overview) |
| 2 | **Included CV Modules** | Side-by-side comparison of all 4 projects with 1-Click Colab launch links | [Jump →](#-included-cv-modules) |
| 3 | **System Architecture** | End-to-end visual pipeline connecting image I/O to all 4 deep learning engines | [Jump →](#-system-architecture) |
| 4 | **Complete Tech Stack** | Compact breakdown of models, frameworks, vision libraries, and runtimes | [Jump →](#-complete-tech-stack) |
| 5 | **Module Deep Dives** | Detailed architecture, math/logic, COCO classes, and workflow per project | [Jump →](#-module-deep-dives) |
| 6 | **Quick Start Guide** | How to launch any module in Google Colab or run locally on your machine | [Jump →](#-quick-start-guide) |
| 7 | **Repository Structure** | Clean directory layout across all 4 project folders | [Jump →](#-repository-structure) |
| 8 | **Troubleshooting & FAQ** | Fixes for `cv2_imshow`, `dlib` install, empty face encodings, and Colab GPU | [Jump →](#-troubleshooting--faq) |
| 9 | **License** | MIT License and upstream model weights notice | [Jump →](#-license) |

---

## 🌟 Project Overview

**Detection-CV** unifies four production-inspired Computer Vision pipelines into one clean, modular repository — taking you from **human face localization** and **biometric identity verification** to **80-class scene perception** and **dedicated pedestrian filtering**.

### Why Unify All 4 Projects Here?

- **One Clean Hub for Vision Tasks:** Instead of juggling separate repositories for each detector, all four notebooks, Python scripts, and module dependencies live together with consistent structure.
- **Zero Local GPU Needed:** Every module ships with a dedicated `.ipynb` notebook configured for **Google Colab (T4 GPU)** using interactive `google.colab.files.upload()` and `cv2_imshow()` rendering.
- **Real Deep Learning Backbones:** Uses proven architectures across distinct CV paradigms — **RetinaFace FPN** for multi-scale face localization, **dlib ResNet-34 128D** for metric identity matching, and **Ultralytics YOLOv8 Nano** for real-time object & pedestrian detection.
- **Modular & Easy to Extend:** Each project sits in its own isolated folder with its own `README.md`, `requirements.txt`, `.py` script, and `.ipynb` notebook, making it simple to reuse or combine pipelines (for example, detecting faces with RetinaFace before running recognition, or pairing YOLOv8 pedestrians with surveillance alerts).

> [!TIP]
> **Ideal For:** Computer Vision learners, portfolio demonstrations, smart-city/surveillance prototypes, and developers testing RetinaFace, dlib embeddings, and YOLOv8 side-by-side.

---

## 🧩 Included CV Modules

| # | Module | Model / Backbone | Core Logic / Filter | Notebook | Folder |
| :-: | :--- | :--- | :--- | :-: | :--- |
| 1 | **Face Detection** | `RetinaFace` (FPN) | Extracts `facial_area` `[x1, y1, x2, y2]` bounding boxes | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/face-detection/Face-detection.ipynb) | [`face-detection/`](face-detection/) |
| 2 | **Face Recognition** | `face_recognition` (`dlib` ResNet-34) | 128D Euclidean distance `< 0.40` (`Matched` vs `Unknown`) | [![Colab](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/face-recognition/Face-recognition.ipynb) | [`face-recognition/`](face-recognition/) |
| 3 | **Object Detection** | `Ultralytics YOLOv8n` (`yolov8n.pt`) | 80 MS COCO classes + `results[0].plot()` rendering | [![Colab](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/object-detection/Object-detection.ipynb) | [`object-detection/`](object-detection/) |
| 4 | **Pedestrian Detection** | `Ultralytics YOLOv8n` (`yolov8n.pt`) | Filters `int(box.cls[0]) == 0` (`person`) + `"Person"` label | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Detection-CV/blob/main/pedestrian-detection/Pedestrian-detection.ipynb) | [`pedestrian-detection/`](pedestrian-detection/) |

---

## 📐 System Architecture

```mermaid
flowchart TD
    Input["Input Image (Colab files.upload or Local Path)"] --> Decode["Image Decode & Color Prep (OpenCV BGR / PIL RGB)"]

    Decode --> M1["1. Face Detection (RetinaFace FPN)"]
    Decode --> M2["2. Face Recognition (dlib 128D ResNet)"]
    Decode --> M3["3. Object Detection (YOLOv8n MS COCO)"]
    Decode --> M4["4. Pedestrian Detection (YOLOv8n Class-0)"]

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
| **Face Detector** | `retina-face` (TensorFlow / Keras) | `face-detection` | Single-stage FPN multi-scale face & landmark localization |
| **Face Embeddings** | `face_recognition` + `dlib` (ResNet-34) | `face-recognition` | Maps faces into 128D Euclidean embedding vectors |
| **Object & Pedestrian** | `ultralytics` (`YOLOv8n` + PyTorch) | `object-detection`, `pedestrian-detection` | Anchor-free 80-class COCO detection & NMS filtering |
| **Vision & Rendering** | `opencv-python-headless` (`cv2`) | All 4 modules | Image decoding, BGR conversion, boxes, and text labels |
| **Image & Array I/O** | `Pillow (PIL)` + `NumPy` | `pedestrian-detection`, `face-recognition` | RGB image loading and fast matrix conversion |
| **Cloud Runtime** | Google Colab (T4 GPU) + `google.colab` | All `.ipynb` notebooks | Interactive file upload (`files.upload`) & `cv2_imshow` |

---

## 🔬 Module Deep Dives

### 1. 👤 Face Detection (`face-detection/`)

Uses **RetinaFace**, a single-stage multi-task neural network powered by a Feature Pyramid Network (FPN) to accurately detect faces across extreme scales, angles, and occlusions (masks, hats, sunglasses).

- **Pipeline:** `cv2.imread()` → `RetinaFace.detect_faces(img)` → iterate dictionary values → unpack `face["facial_area"]` (`x1, y1, x2, y2`) → `cv2.rectangle(..., (0, 255, 0), 2)` → `cv2_imshow(img)`.
- **Why RetinaFace:** Outperforms classical Haar Cascades and HOG detectors on tiny crowd faces and tilted poses.
- **Module Docs:** [`face-detection/README.md`](face-detection/README.md)

---

### 2. 🔍 Face Recognition (`face-recognition/`)

Performs 1-to-1 biometric identity matching between a **Known Reference Image** and a **Test Query Image** using `dlib`'s deep metric ResNet-34 encoder.

- **Mathematical Intuition:** Given reference encoding $\mathbf{u} \in \mathbb{R}^{128}$ and query encoding $\mathbf{v} \in \mathbb{R}^{128}$:

$$D(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_{i=1}^{128} (u_i - v_i)^2}$$

| Distance Threshold | Decision Label | Meaning |
| :---: | :---: | :--- |
| $D(\mathbf{u}, \mathbf{v}) < 0.40$ | **`Matched`** | Strong confidence that both faces belong to the same person |
| $D(\mathbf{u}, \mathbf{v}) \ge 0.40$ | **`Unknown`** | Identities do not match under strict thresholding |

- **Pipeline:** Upload known & test images → `face_encodings()` (128D vectors) → `face_distance()` → threshold check (`< 0.40`) → `face_locations()` → draw bounding box + label → `cv2_imshow(img)`.
- **Module Docs:** [`face-recognition/README.md`](face-recognition/README.md)

---

### 3. 📦 Object Detection (`object-detection/`)

Runs **Ultralytics YOLOv8 Nano (`yolov8n.pt`)** pre-trained on all **80 classes of MS COCO**, detecting multiple simultaneous categories and plotting color-coded bounding boxes and confidence percentages via `results[0].plot()`.

| COCO Category Group | Example Detected Classes |
| :--- | :--- |
| **People & Accessories** | `person`, `backpack`, `umbrella`, `handbag`, `tie`, `suitcase` |
| **Vehicles & Transport** | `bicycle`, `car`, `motorcycle`, `airplane`, `bus`, `train`, `truck`, `boat` |
| **Traffic & Outdoor** | `traffic light`, `fire hydrant`, `stop sign`, `parking meter`, `bench` |
| **Animals** | `bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe` |
| **Electronics & Office** | `tv`, `laptop`, `mouse`, `remote`, `keyboard`, `cell phone`, `book`, `clock` |
| **Food & Dining** | `bottle`, `wine glass`, `cup`, `fork`, `knife`, `spoon`, `bowl`, `banana`, `apple`, `pizza` |

- **Module Docs:** [`object-detection/README.md`](object-detection/README.md)

---

### 4. 🚶 Pedestrian Detection (`pedestrian-detection/`)

Specializes **YOLOv8 Nano (`yolov8n.pt`)** for **smart-city surveillance, crosswalk analytics, and ADAS pedestrian perception** by isolating MS COCO Class `0` (`person`) and filtering out all non-human objects.

- **Pipeline:** `Image.open().convert("RGB")` (PIL) → `np.array()` → `cv2.cvtColor(..., cv2.COLOR_RGB2BGR)` → `model(img)` → filter `int(box.cls[0]) == 0` → draw green bounding box + `"Person"` label → `cv2_imshow(img)`.
- **Real-World Use Cases:** Forward-collision warning / ADAS, crosswalk density monitoring, retail foot-traffic analytics, and restricted-zone intrusion alerts.
- **Module Docs:** [`pedestrian-detection/README.md`](pedestrian-detection/README.md)

---

## 🚀 Quick Start Guide

### Option A: Run in Google Colab (1-Click, Zero Setup)

1. Click any **Colab** badge in the [Included CV Modules](#-included-cv-modules) table above.
2. *(Optional for faster inference)* Select `Runtime → Change runtime type → T4 GPU`.
3. Run the notebook cell (`▶`) — required packages and pre-trained weights install automatically.
4. Upload an image when prompted (`files.upload()`) to view the annotated output instantly.

### Option B: Run Locally on Your Machine

1. **Clone the unified repository:**
   ```bash
   git clone https://github.com/dipzz0/Detection-CV.git
   cd Detection-CV
   ```
2. **Install dependencies (all modules or a single module):**
   ```bash
   # Install dependencies for all 4 modules:
   pip install -r requirements.txt

   # Or install for a single module (example: object-detection):
   pip install -r object-detection/requirements.txt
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
├── README.md                              # Unified documentation & module index
├── requirements.txt                       # Combined dependencies across all modules
├── .gitignore                             # Excludes weights, caches, and env files
├── LICENSE                                # MIT License
│
├── face-detection/
│   ├── README.md                          # RetinaFace module documentation
│   ├── Face-detection.ipynb               # Colab notebook
│   ├── Face-detection.py                  # Python script
│   └── requirements.txt                   # Module dependencies
│
├── face-recognition/
│   ├── README.md                          # dlib 128D recognition module docs
│   ├── Face-recognition.ipynb             # Colab notebook
│   ├── Face-recognition.py                # Python script
│   └── requirements.txt                   # Module dependencies
│
├── object-detection/
│   ├── README.md                          # YOLOv8n MS COCO module docs
│   ├── Object-detection.ipynb             # Colab notebook
│   ├── Object-detection.py                # Python script
│   └── requirements.txt                   # Module dependencies
│
└── pedestrian-detection/
    ├── README.md                          # YOLOv8n Class-0 pedestrian module docs
    ├── Pedestrian-detection.ipynb         # Colab notebook
    ├── Pedestrian-detection.py            # Python script
    └── requirements.txt                   # Module dependencies
```

---

## 🔧 Troubleshooting & FAQ

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| **`ModuleNotFoundError: No module named 'google.colab'`** | Running the Colab `.py` script directly on a local PC. | Replace `files.upload()` with a local path and replace `cv2_imshow()` with `cv2.imshow()` + `cv2.waitKey(0)`. |
| **`IndexError: list index out of range` in Face Recognition** | No face was detected in either the known or test image (`face_encodings(...)` returned `[]`). | Upload clearer, front-facing images with good lighting before re-running. |
| **`dlib` installation fails locally on Windows** | Missing CMake or C++ Build Tools required to compile `dlib`. | Install CMake + Visual Studio C++ Build Tools, or run `Face-recognition.ipynb` directly on Google Colab. |
| **No boxes drawn in Face Detection** | `RetinaFace.detect_faces(img)` returned an empty tuple when zero faces were found. | Use an image with visible faces; the script guards with `isinstance(faces, dict)`. |
| **Slow inference on Colab CPU** | Runtime hardware accelerator is set to CPU. | Switch via `Runtime → Change runtime type → T4 GPU` before running. |

---

## 📄 License

This repository is licensed under the [MIT License](LICENSE).  
Pre-trained weights (`RetinaFace`, `dlib`, and `Ultralytics YOLOv8`) remain subject to their respective upstream licenses.
