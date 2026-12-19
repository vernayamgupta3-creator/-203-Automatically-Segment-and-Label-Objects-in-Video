# How to Use the Automatic Traffic Video Segmentation Pipeline

This guide explains how to run the complete traffic-video segmentation and labeling pipeline.

---

## 1. Prepare the Project

Clone or download the repository and open the project directory in MATLAB.

The repository should contain:

```text
-203-Automatically-Segment-and-Label-Objects-in-Video/
│
├── Final_Traffic_Segmentation_Pipeline.m
├── VideoLabelingProject1000/
│   └── GroundTruthProject/
│       └── labelDefinitions.mat
├── docs/
├── LICENSE
└── .gitignore
```

---

## 2. Add the Trained Models

The pipeline requires the trained model file:

```text
FINAL_SUBMISSION/Final_Models.mat
```

Create the `FINAL_SUBMISSION` folder if it does not exist.

Place the MAT-file inside:

```text
FINAL_SUBMISSION/
└── Final_Models.mat
```

The file must contain:

```matlab
yoloxDetector
sam
camvidNet
```

These correspond to:

- YOLOX object detector
- Segment Anything Model
- DeepLab semantic segmentation network

---

## 3. Set the MATLAB Current Folder

In MATLAB, set the repository root as the current folder.

For example:

```matlab
cd('C:\path\to\-203-Automatically-Segment-and-Label-Objects-in-Video');
```

Verify the current folder with:

```matlab
pwd
```

---

## 4. Verify the Required Model File

Before running the pipeline, verify that the model file exists:

```matlab
exist(fullfile(pwd,'FINAL_SUBMISSION','Final_Models.mat'),'file')
```

Expected result:

```text
ans =

     2
```

---

## 5. Run the Pipeline

Run:

```matlab
Final_Traffic_Segmentation_Pipeline
```

The pipeline loads the three trained models automatically.

---

## 6. Select a Traffic Video

A file-selection window will appear.

Select a traffic video with one of the supported extensions:

```text
.mp4
.avi
.mov
.m4v
```

The pipeline displays information about the selected video, including:

- File name
- Frame rate
- Duration

---

## 7. Frame Sampling

The pipeline processes the video at:

**1 frame per second**

For example, a video lasting approximately 63 seconds will produce approximately 63 sampled frames, subject to the sampling logic and video duration.

This reduces processing requirements compared with running inference on every original video frame.

---

## 8. DeepLab Semantic Segmentation

For every sampled frame, DeepLab performs semantic segmentation.

The pipeline recognizes scene-level classes including:

- Road
- Footpath
- Building
- Tree
- Pole
- Fence

The semantic prediction is resized and aligned with the original video frame dimensions.

---

## 9. YOLOX Object Detection

YOLOX detects traffic objects.

The detection categories are mapped into the project label classes:

| YOLOX Category | Project Label |
|---|---|
| Car | Vehicle |
| Truck | Vehicle |
| Motorcycle | Vehicle |
| Person | Pedestrian |
| Traffic light | TrafficLight |

The detected bounding boxes are then used as prompts for SAM.

---

## 10. SAM Instance Segmentation

SAM generates pixel-level masks for the detected objects.

The resulting masks are converted into the project's unified class representation:

- Vehicle
- Pedestrian
- TrafficLight

---

## 11. Mask Fusion

The semantic segmentation and object masks are combined into a single indexed pixel-label image.

The resulting class IDs are:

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

The generated mask therefore represents the complete traffic scene in a single image.

---

## 12. Generated Pixel Labels

An indexed PNG mask is saved for every successfully processed frame.

The masks are stored inside the video's result directory under:

```text
PixelLabels/
```

Each mask contains class IDs rather than ordinary RGB color values.

This makes the masks suitable for pixel-label workflows.

---

## 13. Generated Videos

The pipeline generates video outputs for visualization.

These include:

### Processed Video

Contains the sampled video frames used by the pipeline.

### Masked Video

Contains a color visualization of the generated segmentation masks.

The masked video is intended for visual inspection rather than as the underlying training-label representation.

---

## 14. Ground Truth Dataset

After all frames have been processed, the pipeline creates a MATLAB Ground Truth dataset.

The generated dataset contains:

- Video source information
- Label definitions
- Pixel-label mask references
- Corresponding timestamps

The Ground Truth dataset is saved as:

```text
Final_GroundTruth.mat
```

---

## 15. MATLAB Video Labeler

After successful Ground Truth creation, the pipeline opens MATLAB Video Labeler automatically.

The generated Ground Truth dataset can then be inspected within the MATLAB labeling environment.

This allows the automatically generated labels to be reviewed and manually refined if required.

---

## 16. Pipeline Settings

The pipeline also saves its configuration information as:

```text
Final_Pipeline_Settings.mat
```

This provides a record of important processing settings used during execution.

---

## 17. Expected Console Output

A successful execution reports information similar to:

```text
Video selected: ...
Frame rate: ...
Duration: ...

Frames processed: 63
Masks saved: 63

Ground Truth dataset created successfully!
```

The exact frame and mask counts depend on the selected video.

---

## 18. Output Directory

Results are stored in a folder associated with the selected video.

A typical structure is:

```text
<VideoName>_Results/
│
├── PixelLabels/
│   ├── frame_000001.png
│   ├── frame_000002.png
│   ├── frame_000003.png
│   └── ...
│
├── video_<VideoName>_ProcessedVideo.mp4
├── <VideoName>_MaskedVideo.mp4
├── Final_GroundTruth.mat
└── Final_Pipeline_Settings.mat
```

Generated result folders are excluded from Git version control.

---

## 19. Recommended Validation

After execution, verify:

### Frame processing

Check that the number of processed frames is greater than zero.

### Pixel labels

Confirm that the expected number of PNG masks has been generated.

### Mask visualization

Open the masked video and inspect whether the segmentation regions appear correctly.

### Ground Truth

Confirm that:

```text
Final_GroundTruth.mat
```

was successfully created.

### Video Labeler

Confirm that MATLAB Video Labeler opens without errors.

---

## 20. Common Problems

### Problem: `Final_Models.mat` not found

Check that the file is located at:

```text
FINAL_SUBMISSION/Final_Models.mat
```

and that MATLAB is using the repository root as the current folder.

---

### Problem: Missing model variable

Check the contents of the MAT-file:

```matlab
whos('-file',fullfile(pwd,'FINAL_SUBMISSION','Final_Models.mat'))
```

The required variables are:

```text
yoloxDetector
sam
camvidNet
```

---

### Problem: Label definitions error

Verify that this file exists:

```text
VideoLabelingProject1000/GroundTruthProject/labelDefinitions.mat
```

---

### Problem: Output folder already exists

The pipeline intentionally avoids accidentally overwriting an existing result folder.

Rename or remove the previous result folder before running the same video again.

---

### Problem: No frames are processed

Check:

- The video can be opened normally.
- The video duration is greater than zero.
- The selected file is a supported video format.

---

## 21. Recommended Workflow

For best results:

```text
Clone Repository
       ↓
Install MATLAB Requirements
       ↓
Add Final_Models.mat
       ↓
Set Repository as Current Folder
       ↓
Run Final_Traffic_Segmentation_Pipeline
       ↓
Select Traffic Video
       ↓
Automatic Detection + Segmentation
       ↓
Pixel Masks Generated
       ↓
Ground Truth Created
       ↓
Open MATLAB Video Labeler
       ↓
Review / Refine Labels
```

---

## 22. Manual Label Refinement

The generated masks are automated predictions and should not automatically be assumed to be perfect ground truth.

For high-quality dataset creation:

1. Open the generated Ground Truth dataset.
2. Inspect the generated masks.
3. Correct inaccurate boundaries.
4. Check missed objects.
5. Verify class assignments.
6. Save the refined annotations.

This produces a higher-quality dataset for subsequent machine-learning experiments.
