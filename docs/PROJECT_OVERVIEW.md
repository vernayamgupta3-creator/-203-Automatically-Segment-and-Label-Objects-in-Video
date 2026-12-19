# Project Overview

## 1. Problem Statement

Creating pixel-level annotations for traffic videos is a demanding manual task.

A single traffic frame may contain multiple types of objects and environmental regions, including vehicles, pedestrians, traffic lights, roads, buildings, trees, poles, footpaths, and fences.

Manually tracing these regions frame by frame requires substantial time and effort.

This project addresses the problem by developing an automated pipeline that combines object detection, instance segmentation, and semantic segmentation to generate initial pixel-level annotations automatically.

---

## 2. Project Objective

The primary objective is to develop an end-to-end system capable of:

1. Reading a traffic video.
2. Sampling video frames automatically.
3. Detecting traffic-related objects.
4. Generating pixel-level masks for detected objects.
5. Performing semantic segmentation of the surrounding scene.
6. Combining the model outputs into a unified label map.
7. Saving pixel-label masks as indexed PNG images.
8. Generating visualization videos.
9. Creating a MATLAB Ground Truth dataset.
10. Opening the resulting dataset in MATLAB Video Labeler.

The overall goal is to reduce manual annotation effort while maintaining a workflow that allows human verification and refinement.

---

## 3. Proposed Solution

The project uses a hybrid deep-learning approach.

### Object Detection

YOLOX identifies traffic objects and provides their locations.

### Instance Segmentation

SAM uses the detected object regions to generate pixel-level masks.

### Semantic Segmentation

DeepLab identifies scene-level semantic regions.

### Label Fusion

The predictions from the different models are converted into a common class representation and combined into a single pixel-label map.

---

## 4. Project Workflow

```text
Input Traffic Video
        │
        ▼
Frame Sampling
        │
        ├───────────────────┐
        ▼                   ▼
      YOLOX              DeepLab
        │                   │
        ▼                   ▼
Bounding Boxes        Semantic Mask
        │                   │
        ▼                   │
       SAM                  │
        │                   │
        ▼                   │
Object Pixel Masks          │
        │                   │
        └─────────┬─────────┘
                  ▼
             Mask Fusion
                  │
                  ▼
         Unified Pixel Labels
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
    PNG Masks          Masked Video
        │
        ▼
Ground Truth Dataset
        │
        ▼
MATLAB Video Labeler
```

---

## 5. Target Classes

The final unified label space contains:

| ID | Class |
|---:|---|
| 0 | Background |
| 1 | Road |
| 2 | Footpath |
| 3 | Building |
| 4 | Tree |
| 5 | Pole |
| 6 | Vehicle |
| 7 | Pedestrian |
| 8 | TrafficLight |
| 9 | Fence |

---

## 6. Why Combine Multiple Models?

A traffic scene contains different types of visual information.

Large regions such as roads and buildings are naturally represented as semantic regions, while vehicles and pedestrians are better represented as individual objects.

The project therefore uses:

**DeepLab** for scene-level semantic segmentation.

**YOLOX + SAM** for object-level segmentation.

This hybrid strategy allows the final pixel-label map to represent both environmental regions and individual traffic objects.

---

## 7. Key Contributions

### 7.1 Automated Annotation Pipeline

The project automates a multi-stage segmentation workflow that would otherwise require substantial manual intervention.

### 7.2 Hybrid Model Integration

YOLOX, SAM, and DeepLab are integrated into a single processing pipeline.

### 7.3 Unified Multi-Class Representation

Predictions from different models are converted into one consistent label-ID system.

### 7.4 Automated Pixel-Label Generation

The pipeline produces indexed PNG masks corresponding to processed frames.

### 7.5 MATLAB Ground Truth Integration

The generated masks and timestamps are assembled into a MATLAB Ground Truth dataset.

### 7.6 Video Labeler Compatibility

The Ground Truth dataset can be opened directly in MATLAB Video Labeler for inspection and refinement.

---

## 8. Dataset Preparation Workflow

The project can be viewed as an automated dataset-preparation system:

```text
Traffic Video
      ↓
Automatic Inference
      ↓
Initial Pixel Labels
      ↓
Ground Truth Dataset
      ↓
Human Review
      ↓
Corrected Annotations
      ↓
Improved Dataset
```

This human-in-the-loop workflow is useful when automatically generated masks need additional correction before being treated as high-quality annotations.

---

## 9. Expected Benefits

The pipeline provides:

- Reduced manual annotation effort.
- Faster generation of initial segmentation labels.
- Consistent class definitions.
- Reusable processing workflow.
- Direct integration with MATLAB annotation tools.
- A foundation for future traffic-scene segmentation research.

---

## 10. Validation

The complete pipeline has been tested through an end-to-end execution involving:

- Video loading.
- Frame sampling.
- DeepLab inference.
- YOLOX detection.
- SAM segmentation.
- Mask fusion.
- Indexed mask generation.
- Video output generation.
- Ground Truth creation.
- MATLAB Video Labeler integration.

A successful test generated:

```text
63 processed frames
63 pixel-label masks
```

The exact number of processed frames depends on the duration and sampling configuration of the selected video.

---

## 11. Scope

The current implementation focuses on traffic-video segmentation and annotation.

It is intended primarily as:

- A computer-vision research workflow.
- A traffic-scene dataset preparation tool.
- An automated annotation system.
- A MATLAB-based demonstration of hybrid deep-learning segmentation.

It is not intended to replace safety-critical perception systems or production autonomous-driving software.

---

## 12. Future Development

The project can be extended through:

- Multi-object tracking.
- Temporal segmentation consistency.
- Configurable frame sampling.
- Quantitative segmentation metrics.
- Automated mask-quality assessment.
- More traffic categories.
- GPU optimization.
- Batch video processing.
- Interactive mask correction.
- Dataset export for additional deep-learning frameworks.

---

## 13. Project Significance

The main significance of this project is the integration of multiple deep-learning capabilities into a practical annotation workflow.

Instead of treating object detection, instance segmentation, semantic segmentation, and annotation as separate tasks, the project connects them into one reproducible pipeline:

**Detect → Segment → Fuse → Label → Review**

This provides a practical foundation for automated traffic-scene dataset creation and further computer-vision research.