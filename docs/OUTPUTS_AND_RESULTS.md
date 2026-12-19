# Outputs, Results and Validation

## 1. Overview

The Automatic Traffic Video Segmentation Pipeline generates multiple outputs from an input traffic video.

The outputs include:

- Processed video
- Color-visualized segmentation video
- Indexed pixel-label PNG masks
- MATLAB Ground Truth dataset
- Saved pipeline configuration

These outputs support visual inspection, dataset preparation, and further annotation using MATLAB Video Labeler.

---

## 2. Generated Outputs

### 2.1 Processed Video

The processed video contains the sampled original video frames.

The pipeline uses a frame sampling interval of one second.

The processed video is saved at one frame per second.

### 2.2 Masked Video

The masked video provides a colored visualization of the generated segmentation masks.

It helps users visually inspect the predicted regions and object categories.

### 2.3 Pixel-Label PNG Masks

Individual indexed PNG images are generated for each successfully processed frame.

Example:

```text
PixelLabels/
├── frame_000001.png
├── frame_000002.png
├── frame_000003.png
├── frame_000004.png
└── ...
```

Each pixel stores its corresponding class ID.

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

These indexed masks are the primary machine-readable segmentation outputs.

### 2.4 Ground Truth Dataset

The pipeline generates:

```text
Final_GroundTruth.mat
```

This file contains the MATLAB Ground Truth object constructed from the processed video, label definitions, timestamps, and pixel-label data.

### 2.5 Pipeline Settings

The pipeline also saves:

```text
Final_Pipeline_Settings.mat
```

This file stores the pipeline configuration.

---

## 3. Successful Execution Test

The complete pipeline was tested using a traffic video.

### Test Configuration

| Parameter | Observed Value |
|---|---|
| Video duration | Approximately 62.68 seconds |
| Original video frame rate | Approximately 29.97 FPS |
| Processing interval | 1 second |
| Processed frames | 63 |
| Generated masks | 63 |

### Execution Summary

The successful MATLAB execution reported:

```text
Frames processed: 63
Masks saved: 63

Ground Truth dataset created successfully!
MATLAB Video Labeler opened successfully!
```

This confirms that the tested video completed the end-to-end processing workflow.

---

## 4. Validation Performed

The following stages were verified during testing.

| Processing Stage | Validation |
|---|---|
| Video selection | Successful |
| Video frame reading | Successful |
| Frame sampling | Successful |
| DeepLab inference | Executed successfully |
| YOLOX detection | Executed successfully |
| SAM mask generation | Executed successfully |
| Multi-class mask fusion | Executed successfully |
| Indexed PNG generation | 63 masks saved |
| Processed video generation | Successful |
| Masked video generation | Successful |
| Ground Truth construction | Successful |
| Video Labeler integration | Opened successfully |

---

## 5. Ground Truth Validation

The generated Ground Truth dataset connects the processed video with its corresponding pixel-label masks.

The construction involves:

1. Creating a video source from the processed video.
2. Reading its timestamps.
3. Collecting the generated pixel-label files.
4. Aligning the timestamps and mask references.
5. Creating the MATLAB Ground Truth object.

The pipeline verifies that the number of timestamps and mask files match before constructing the dataset.

This helps prevent incorrect frame-to-mask associations.

---

## 6. Visual Inspection

The generated masked video can be used to inspect:

- Road-region segmentation.
- Footpath segmentation.
- Building and environmental regions.
- Vehicle masks.
- Pedestrian masks.
- Traffic-light masks.
- Overall multi-class segmentation consistency.

The indexed PNG masks can also be inspected individually.

**Recommended repository evidence:**

Add screenshots showing:

1. An original traffic-video frame.
2. Its corresponding colored segmentation result.
3. An indexed pixel-label mask.
4. The MATLAB Video Labeler interface displaying the Ground Truth dataset.
5. MATLAB Command Window output showing successful processing.

Store these screenshots in:

```text
docs/images/
```

Use descriptive filenames such as:

```text
original_frame.png
segmentation_result.png
pixel_label_mask.png
video_labeler.png
execution_summary.png
```

Only add genuine screenshots from actual project execution.

---

## 7. Understanding the Results

The successful execution demonstrates that the different model components can operate together in a unified MATLAB workflow.

YOLOX provides traffic-object detections, SAM generates object masks, and DeepLab provides semantic scene predictions.

The combined outputs are converted into indexed pixel-label images.

These masks are then associated with the processed video to construct a Ground Truth dataset.

---

## 8. Important Evaluation Considerations

Successful pipeline execution does not automatically establish segmentation accuracy.

The current validation confirms successful execution and output generation, but it does not independently establish:

- Mean Intersection over Union (mIoU).
- Dice coefficient.
- Precision.
- Recall.
- Object detection mAP.
- Processing speed improvements.
- Temporal segmentation consistency.

These metrics require suitable reference annotations and separate quantitative experiments