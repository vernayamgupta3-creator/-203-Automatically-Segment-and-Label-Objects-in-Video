# System Architecture

## 1. Architecture Overview

The project implements a hybrid deep-learning architecture for automatic traffic-video segmentation.

Instead of using a single model for every segmentation task, the pipeline assigns different responsibilities to specialized models:

```text
                    INPUT VIDEO
                        │
                        ▼
                 FRAME SAMPLING
                  1 FRAME / SEC
                        │
              ┌─────────┴─────────┐
              │                   │
              ▼                   ▼
        YOLOX DETECTION       DeepLab
              │            Semantic Segmentation
              ▼                   │
       Object Bounding            │
            Boxes                 │
              │                   │
              ▼                   │
             SAM                  │
      Instance Segmentation       │
              │                   │
              └─────────┬─────────┘
                        ▼
                 MASK FUSION
                        │
                        ▼
             UNIFIED PIXEL LABEL
                        │
             ┌──────────┴──────────┐
             ▼                     ▼
       INDEXED PNG MASKS      VISUALIZATION
             │                     │
             ▼                     ▼
       GROUND TRUTH          MASKED VIDEO
             │
             ▼
      MATLAB VIDEO LABELER
```

---

# 2. Input Video Processing

The pipeline begins by allowing the user to select a traffic video.

Supported formats include:

- MP4
- AVI
- MOV
- M4V

The video is sampled at one frame per second.

For every selected timestamp, the corresponding frame is read and passed through the segmentation pipeline.

This sampling strategy reduces the computational workload while maintaining temporal coverage of the video.

---

# 3. YOLOX Object Detection

YOLOX is responsible for detecting traffic-related objects.

The detector produces object-level predictions containing information such as:

- Object category
- Bounding-box coordinates
- Detection confidence

The project maps detector categories into the unified label space.

### Detection Mapping

| YOLOX Category | Unified Project Class |
|---|---|
| Car | Vehicle |
| Truck | Vehicle |
| Motorcycle | Vehicle |
| Person | Pedestrian |
| Traffic light | TrafficLight |

The bounding boxes produced by YOLOX are subsequently passed to SAM.

---

# 4. Segment Anything Model

The Segment Anything Model is used for pixel-level segmentation of detected objects.

YOLOX provides the object location while SAM provides the corresponding pixel mask.

Conceptually:

```text
YOLOX
  │
  ├── Object category
  │
  └── Bounding box
          │
          ▼
         SAM
          │
          ▼
    Pixel-level mask
```

This combination separates the tasks of:

**Where is the object?**

from:

**Which pixels belong to the object?**

The resulting masks are assigned to the appropriate project class.

---

# 5. DeepLab Semantic Segmentation

DeepLab performs semantic segmentation of the traffic scene.

It identifies scene-level regions such as:

- Road
- Footpath
- Building
- Tree
- Pole
- Fence

Unlike the YOLOX + SAM branch, DeepLab does not primarily distinguish individual object instances.

Instead, it assigns semantic classes to pixels throughout the scene.

---

# 6. DeepLab Preprocessing

Before semantic segmentation, the input frame is resized to the spatial dimensions expected by the trained DeepLab network.

The project performs the necessary image resizing and padding operations before inference.

After prediction, the segmentation result is transformed back to the original frame dimensions.

This ensures that the resulting semantic mask aligns spatially with the original video frame.

---

# 7. Multi-Model Mask Fusion

The outputs from the two segmentation branches are combined:

```text
             DeepLab Mask
                  │
                  │
                  ▼
YOLOX → SAM → Object Masks
                  │
                  ▼
             MASK FUSION
                  │
                  ▼
        Unified Pixel Label
```

The final mask contains both:

### Scene-level classes

- Road
- Footpath
- Building
- Tree
- Pole
- Fence

### Object-level classes

- Vehicle
- Pedestrian
- TrafficLight

The resulting representation therefore describes both the environment and individual traffic objects.

---

# 8. Unified Label Representation

The project uses integer class IDs for the final pixel-label representation.

| ID | Label |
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

These IDs are used when generating indexed PNG masks.

---

# 9. Indexed Pixel-Label Generation

After mask fusion, the final class map is saved as an indexed PNG image.

Each pixel contains a class ID rather than a descriptive text label.

For example:

```text
Pixel value 0 → Background
Pixel value 1 → Road
Pixel value 6 → Vehicle
Pixel value 7 → Pedestrian
```

This representation is suitable for pixel-label dataset workflows.

The project generates one mask for each successfully processed frame.

---

# 10. Visualization

The indexed masks are also converted into colored visualizations.

This provides an intuitive way to inspect the segmentation results.

Two types of video outputs are generated:

### Processed Video

Contains the sampled frames used during processing.

### Masked Video

Displays the segmentation results using the project color map.

The visualization is intended for human inspection, while the indexed PNG files remain the machine-readable segmentation representation.

---

# 11. Ground Truth Generation

After processing all frames, the pipeline creates a MATLAB Ground Truth dataset.

The Ground Truth construction combines:

- Video source
- Label definitions
- Pixel-label mask files
- Corresponding timestamps

Conceptually:

```text
Processed Video
       │
       ▼
Video Source
       │
       ├───────────────┐
       ▼               ▼
Timestamps       Pixel Label PNGs
       │               │
       └───────┬───────┘
               ▼
        MATLAB Ground Truth
```

The generated Ground Truth object can then be opened in MATLAB Video Labeler.

---

# 12. MATLAB Video Labeler Integration

The project integrates the automated segmentation pipeline with MATLAB Video Labeler.

After successful Ground Truth creation:

```text
Automatic Segmentation
        ↓
Ground Truth Dataset
        ↓
MATLAB Video Labeler
        ↓
Human Review
        ↓
Optional Label Correction
```

This creates a practical human-in-the-loop workflow.

Automated predictions provide an initial annotation, while the human annotator can inspect and refine the results.

---

# 13. Data Flow

The complete data flow can be summarized as:

```text
Traffic Video
     │
     ▼
Frame Sampling
     │
     ├───────────────────────┐
     ▼                       ▼
YOLOX                   DeepLab
     │                       │
     ▼                       ▼
Bounding Boxes          Scene Mask
     │                       │
     ▼                       │
SAM                         │
     │                       │
     ▼                       │
Object Masks                │
     │                       │
     └───────────┬───────────┘
                 ▼
            Mask Fusion
                 │
                 ▼
       Unified Pixel Labels
                 │
       ┌─────────┴─────────┐
       ▼                   ▼
  PNG Masks           Masked Video
       │
       ▼
Ground Truth Dataset
       │
       ▼
MATLAB Video Labeler
```

---

# 14. Advantages of the Hybrid Architecture

## Specialized Processing

Each model performs a task for which it is well suited.

## Unified Output

Different model predictions are converted into one consistent label space.

## Automated Annotation

The system reduces the amount of manual pixel-level annotation required.

## MATLAB Integration

The generated data can directly participate in MATLAB Ground Truth and Video Labeler workflows.

## Extensibility

Additional object categories or semantic classes can be incorporated into the unified label representation.

---

# 15. Important Design Considerations

The fusion process requires consistent:

- Image dimensions
- Class IDs
- Label definitions
- Mask data types
- Timestamp alignment

The pipeline therefore performs explicit resizing, cropping, label mapping, and timestamp association before constructing the Ground Truth dataset.

---

# 16. Human-in-the-Loop Design

The architecture is not intended to eliminate human verification completely.

Instead, it follows an:

**Automatic Annotation → Human Verification → Refined Dataset**

workflow.

This is particularly important when the generated masks are intended to serve as high-quality training or evaluation data.

---

# 17. Future Architectural Extensions

The current architecture can be extended with:

### Object Tracking

Track detected objects between sampled frames.

### Temporal Consistency

Use neighboring frames to improve mask stability.

### Instance IDs

Maintain separate identities for individual vehicles and pedestrians.

### Higher Sampling Rate

Increase processing from one frame per second to a configurable rate.

### Quantitative Evaluation

Add automated calculation of:

- Intersection over Union (IoU)
- Dice coefficient
- Precision
- Recall
- F1 score

### Performance Optimization

Introduce GPU-aware batch processing and optimized inference pipelines.

---

## Summary

The project combines **YOLOX**, **SAM**, and **DeepLab** into a unified traffic-video segmentation workflow.

YOLOX provides object localization, SAM provides object-level pixel masks, and DeepLab provides scene-level semantic segmentation.

Their outputs are fused into a unified indexed pixel-label representation that can be automatically converted into a MATLAB Ground Truth dataset and inspected using MATLAB Video Labeler.
