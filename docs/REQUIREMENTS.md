# System Requirements

## 1. MATLAB Version

The project was developed and tested using:

**MATLAB R2025b Update 7**

The pipeline may work with other MATLAB releases, but compatibility should be verified because deep-learning and Video Labeler APIs can change between releases.

---

## 2. Required MATLAB Toolboxes

The following MATLAB capabilities are required for the complete pipeline:

| Toolbox | Purpose |
|---|---|
| Deep Learning Toolbox | Loading and executing DeepLab, YOLOX, and SAM models |
| Computer Vision Toolbox | Object detection, video processing, and Video Labeler functionality |
| Image Processing Toolbox | Image resizing, mask processing, and visualization |

Additional toolbox dependencies may be required by the specific trained models.

---

## 3. Hardware

### Recommended

A GPU-compatible MATLAB environment is recommended for practical processing speed, particularly when running YOLOX, SAM, and DeepLab.

### CPU

The pipeline can be executed on CPU-compatible systems, although deep-learning inference may be significantly slower.

---

## 4. Required Model File

The pipeline expects the trained models to be available in:

```text
FINAL_SUBMISSION/Final_Models.mat
```

The MAT-file must contain these variables:

```matlab
yoloxDetector
sam
camvidNet
```

### Model roles

| Variable | Model | Purpose |
|---|---|---|
| `yoloxDetector` | YOLOX | Traffic-object detection |
| `sam` | Segment Anything Model | Instance-level object segmentation |
| `camvidNet` | DeepLab | Semantic road-scene segmentation |

The trained model file is not tracked in this repository because it may be large.

---

## 5. Required Supporting File

The pipeline also requires:

```text
VideoLabelingProject1000/
└── GroundTruthProject/
    └── labelDefinitions.mat
```

This file contains the label definitions used when constructing the MATLAB Ground Truth dataset.

---

## 6. Input Video Requirements

The pipeline supports common video formats including:

- `.mp4`
- `.avi`
- `.mov`
- `.m4v`

The selected video should contain a traffic or road scene appropriate for the trained models.

---

## 7. Expected Input Characteristics

The system is designed for traffic-scene videos containing objects and regions such as:

- Vehicles
- Pedestrians
- Traffic lights
- Roads
- Footpaths
- Buildings
- Trees
- Poles
- Fences

Performance may decrease when the video contains severe motion blur, extreme lighting conditions, heavy occlusion, very small objects, or scenes substantially different from the training data.

---

## 8. Storage Requirements

Additional disk space is required for generated:

- Processed videos
- Masked videos
- Pixel-label PNG files
- Ground Truth MAT-files

Generated results are excluded from Git version control through `.gitignore`.

---

## 9. Internet Requirements

Internet access is not required during normal inference if all required MATLAB toolboxes, model files, and project files are already installed locally.

Internet access may be required separately to obtain MATLAB packages, pretrained models, or project dependencies.

---

## 10. Compatibility Checklist

Before running the pipeline, verify:

- [ ] MATLAB is installed.
- [ ] Required toolboxes are installed.
- [ ] `Final_Models.mat` is available.
- [ ] `yoloxDetector` exists.
- [ ] `sam` exists.
- [ ] `camvidNet` exists.
- [ ] `labelDefinitions.mat` exists.
- [ ] The repository is the MATLAB current folder.
- [ ] The input traffic video is accessible.
- [ ] Sufficient storage is available for generated outputs.

---

## 11. Recommended Environment

For the most reproducible results, use the same MATLAB release and model versions used during development.

**Development environment:** MATLAB R2025b Update 7 on Windows.