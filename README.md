# 🚦 Automatic Traffic Video Segmentation and Labeling

### YOLOX + SAM + DeepLab | MATLAB | Multi-Class Pixel-Level Segmentation

An end-to-end MATLAB pipeline for automatically detecting, segmenting, labeling, and preparing traffic-video data for **MATLAB Video Labeler**.

---

## 🎯 Project Overview

Manual pixel-level annotation of traffic videos is time-consuming and difficult to scale.

This project automates the annotation workflow by combining three deep-learning approaches:

**YOLOX** → traffic-object detection  
**SAM** → object-level pixel segmentation  
**DeepLab** → semantic road-scene segmentation

The outputs are fused into a unified multi-class pixel-label representation.

The pipeline then automatically generates segmentation masks, visualization videos, and a MATLAB `groundTruth` dataset that can be opened directly in **MATLAB Video Labeler**.

---

## ✨ Key Features

- 🚗 Automatic vehicle detection and segmentation
- 🚶 Pedestrian detection and segmentation
- 🚦 Traffic-light detection and segmentation
- 🛣️ Road-scene semantic segmentation
- 🏢 Building, tree, pole, footpath, and fence segmentation
- 🎨 Multi-class pixel-label mask generation
- 🎬 Automated traffic-video processing
- 📁 Indexed PNG mask generation
- 📹 Segmented-video visualization
- 🏷️ MATLAB Ground Truth dataset generation
- 🎯 MATLAB Video Labeler integration
- ⚙️ Reproducible end-to-end processing pipeline

---

## 🧠 Model Architecture

```text
                    TRAFFIC VIDEO
                         │
                         ▼
                 FRAME SAMPLING
                  1 FRAME / SEC
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
         YOLOX DETECTOR          DeepLab
              │              Semantic Segmentation
              ▼                     │
       Object Bounding Boxes       │
              │                     │
              ▼                     │
             SAM                    │
      Instance Segmentation         │
              │                     │
              └──────────┬──────────┘
                         ▼
                  MASK FUSION
                         │
                         ▼
              MULTI-CLASS LABEL MAP
                    │       │
          ┌─────────┘       └─────────┐
          ▼                           ▼
     INDEXED PNG MASKS          COLORED VIDEO
          │
          ▼
    MATLAB GROUND TRUTH
          │
          ▼
    MATLAB VIDEO LABELER
```

---

## 🏷️ Segmentation Classes

| ID | Class | Source |
|---:|---|---|
| 0 | Background | Default |
| 1 | Road | DeepLab |
| 2 | Footpath | DeepLab |
| 3 | Building | DeepLab |
| 4 | Tree | DeepLab |
| 5 | Pole | DeepLab |
| 6 | Vehicle | YOLOX + SAM |
| 7 | Pedestrian | YOLOX + SAM |
| 8 | TrafficLight | YOLOX + SAM |
| 9 | Fence | DeepLab |

---

## 🔬 Why a Hybrid Pipeline?

The project combines **semantic segmentation** and **instance segmentation** instead of depending on a single model.

### DeepLab

Used for large scene-level regions such as:

- Road
- Footpath
- Building
- Tree
- Pole
- Fence

### YOLOX + SAM

Used for individual traffic objects such as:

- Vehicles
- Pedestrians
- Traffic lights

This division allows the pipeline to represent both the **environment** and the **individual objects** in a unified pixel-label image.

---

## 📊 Pipeline Outputs

For each processed video, the system can generate:

| Output | Purpose |
|---|---|
| Processed Video | Sampled video frames |
| Masked Video | Color visualization of segmentation |
| Pixel Label PNGs | Indexed pixel-level masks |
| `Final_GroundTruth.mat` | MATLAB Ground Truth dataset |
| `Final_Pipeline_Settings.mat` | Pipeline configuration |

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/vernayamgupta3-creator/-203-Automatically-Segment-and-Label-Objects-in-Video.git
```

### 2. Open the repository in MATLAB

Set the repository root as the MATLAB current folder.

### 3. Add the trained models

Place the required trained model file at:

```text
FINAL_SUBMISSION/Final_Models.mat
```

The file should provide:

```matlab
yoloxDetector
sam
camvidNet
```

The trained model file is intentionally excluded from Git tracking because of its potentially large size.

### 4. Run the pipeline

```matlab
Final_Traffic_Segmentation_Pipeline
```

### 5. Select a traffic video

Choose an input video in one of the supported formats:

- `.mp4`
- `.avi`
- `.mov`
- `.m4v`

The pipeline processes the video at **one frame per second**.

---

## 📚 Documentation

Detailed documentation is available in the `docs/` directory.

| Document | Description |
|---|---|
| [Project Overview](docs/PROJECT_OVERVIEW.md) | Problem, objectives and project contribution |
| [System Architecture](docs/SYSTEM_ARCHITECTURE.md) | Detailed YOLOX + SAM + DeepLab workflow |
| [Requirements](docs/REQUIREMENTS.md) | MATLAB and toolbox requirements |
| [Installation](docs/INSTALLATION.md) | Environment and project setup |
| [How to Use](docs/HOW_TO_USE.md) | Complete execution procedure |
| [Outputs and Results](docs/OUTPUTS_AND_RESULTS.md) | Generated files and validation |
| [Limitations and Future Work](docs/LIMITATIONS_AND_FUTURE_WORK.md) | Current limitations and improvements |

---

## 📈 Validation

The complete pipeline has been tested end-to-end, including:

- Video selection
- Frame sampling
- DeepLab semantic segmentation
- YOLOX object detection
- SAM mask generation
- Multi-class mask fusion
- Indexed pixel-label PNG creation
- Segmented-video generation
- Ground Truth dataset creation
- MATLAB Video Labeler integration

A successful test processed **63 frames** from a traffic video and generated **63 corresponding pixel-label masks**.

---

## 🎯 Applications

The pipeline can support:

- Intelligent transportation systems
- Autonomous-driving research
- Traffic-scene understanding
- Computer vision dataset generation
- Automated video annotation
- Road infrastructure analysis
- Deep-learning segmentation research

---

## ⚠️ Important Notes

The quality of the generated masks depends on the trained YOLOX, SAM, and DeepLab models and on the quality of the input video.

Automatically generated labels should be reviewed when high-quality ground truth annotations are required.

Generated videos, masks, temporary files, and large model files are excluded from version control where appropriate.

---

## 🔮 Future Improvements

Potential extensions include:

- Temporal tracking between frames
- Temporal mask consistency
- Higher frame sampling rates
- Quantitative IoU and Dice evaluation
- Precision and recall benchmarking
- GPU performance benchmarking
- Additional traffic categories
- Automated mask refinement

---

## 👨‍💻 Author

**Vernayam Gupta**

GitHub: [@vernayamgupta3-creator](https://github.com/vernayamgupta3-creator)

Project repository:

[Automatic Traffic Video Segmentation and Labeling](https://github.com/vernayamgupta3-creator/-203-Automatically-Segment-and-Label-Objects-in-Video)

---

## 📜 License

See the [`LICENSE`](LICENSE) file for licensing information.

---

⭐ **If this project is useful, consider starring the repository.**