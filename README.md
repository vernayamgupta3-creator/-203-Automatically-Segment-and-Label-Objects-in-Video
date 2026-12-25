# Automatically Segment and Label Objects in Video

A MATLAB-based computer vision pipeline that combines YOLOX, Segment Anything Model (SAM), and DeepLab to automatically detect, segment, track, and label objects in traffic videos.

**Project:** MATLAB Challenge Project #203  
**Domain:** Artificial Intelligence · Computer Vision · Deep Learning  
**Platform:** MATLAB R2025b

[Repository](https://github.com/vernayamgupta3-creator/-203-Automatically-Segment-and-Label-Objects-in-Video) · [MathWorks Challenge Project Hub](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub)

---

## 1. Project Overview

Creating pixel-level annotations for traffic scenes is a time-consuming task, particularly when working with video data. This project addresses that challenge through an automated MATLAB workflow combining object detection, instance segmentation, semantic segmentation, and vehicle tracking.

The pipeline uses three complementary models:

- **YOLOX:** Detects relevant traffic objects.
- **Segment Anything Model (SAM):** Generates pixel-level masks for detected objects.
- **DeepLab:** Classifies the surrounding road scene into semantic categories.

The outputs are combined into a unified nine-class pixel-label representation. Vehicle tracking is integrated into the main pipeline to maintain vehicle identities across video frames.

The project also includes a custom automation algorithm for MATLAB Video Labeler, allowing segmentation annotations to be generated automatically.

## 2. Key Features

- Automated traffic-video processing.
- YOLOX-based object detection.
- SAM-based instance segmentation.
- DeepLab-based semantic segmentation.
- Fusion of object-level and scene-level segmentation.
- Nine-class indexed pixel-label generation.
- Persistent vehicle tracking with vehicle IDs.
- Kalman-filter-based motion prediction.
- Hungarian assignment for detection-to-track matching.
- Custom MATLAB Video Labeler automation algorithm.
- MATLAB Ground Truth dataset generation.
- Segmentation evaluation using pixel accuracy and mean IoU.
- Export of segmentation masks, tracking data, and visualization videos.

## 3. System Architecture

The pipeline combines three models to represent both the road environment and individual traffic objects.

```text
                  INPUT TRAFFIC VIDEO
                           |
                           v
                    VIDEO PROCESSING
                           |
             +-------------+-------------+
             |                           |
             v                           v
        YOLOX DETECTOR               DeepLab
        Object Detection        Semantic Segmentation
             |                           |
             v                           v
       Detected Objects             Scene Labels
             |
             v
            SAM
     Instance Segmentation
             |
             +-------------+
                           |
                           v
                      MASK FUSION
                           |
                           v
                  NINE-CLASS LABEL MAP
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
         PNG MASKS    MASKED VIDEO   GROUND TRUTH
                                         |
                                         v
                                 MATLAB VIDEO LABELER

                  VEHICLE TRACKING
                           |
                  Kalman Prediction
                           |
                  Hungarian Assignment
                           |
                  Persistent Vehicle IDs
```

### Role of Each Model

| Model | Responsibility |
|---|---|
| YOLOX | Detects relevant traffic objects |
| SAM | Produces object-level segmentation masks |
| DeepLab | Segments the surrounding road scene |

This hybrid approach combines scene-level understanding with object-level segmentation.

## 4. Segmentation Categories

The system uses nine target categories.

| Pixel Label ID | Category | Segmentation Source |
|---:|---|---|
| 1 | Road | DeepLab |
| 2 | Footpath | DeepLab |
| 3 | Building | DeepLab |
| 4 | Tree | DeepLab |
| 5 | Pole | DeepLab |
| 6 | Vehicle | YOLOX + SAM |
| 7 | Pedestrian | YOLOX + SAM |
| 8 | TrafficLight | YOLOX + SAM |
| 9 | Fence | DeepLab |

Background is represented separately by pixel value `0`.

## 5. Repository Structure

```text
.
├── +vision/
│   └── +labeler/
│       └── TrafficSegmentationAutomation.m
│
├── 01_Original_Models/
│   ├── Final_Models.mat
│   └── labelDefinitions.mat
│
├── 02_Training_Dataset/
│   ├── Images/
│   └── Masks/
│
├── 03_Training_Code/
│   ├── FINAL_TRAFFIC_PIPELINE_TEST.m
│   ├── train_traffic_v2.m
│   └── ...
│
├── 07_Test_Results/
│   ├── Segmentation_IoU_Results.csv
│   ├── Segmentation_Evaluation.mat
│   ├── VideoLabeler_Final_Results/
│   └── download7_Results/
│       ├── Original_vs_Processed.mp4
│       ├── video_download7_ProcessedVideo.mp4
│       ├── download7_MaskedVideo.mp4
│       ├── Final_GroundTruth.mat
│       ├── Final_Pipeline_Settings.mat
│       └── PixelLabels/
│
├── data/
│   └── sample/
│       └── download7.mp4
│
├── docs/
│   ├── HOW_TO_USE.md
│   ├── INSTALLATION.md
│   ├── LIMITATIONS_AND_FUTURE_WORK.md
│   ├── OUTPUTS_AND_RESULTS.md
│   ├── PROJECT_OVERVIEW.md
│   ├── REQUIREMENTS.md
│   └── SYSTEM_ARCHITECTURE.md
│
├── .gitattributes
├── .gitignore
├── LICENSE
└── README.md
```

### Main Files

| File | Purpose |
|---|---|
| `FINAL_TRAFFIC_PIPELINE_TEST.m` | Main segmentation, annotation, and tracking pipeline |
| `TrafficSegmentationAutomation.m` | Custom MATLAB Video Labeler automation algorithm |
| `train_traffic_v2.m` | Semantic segmentation training workflow |
| `Final_Models.mat` | YOLOX, SAM, and DeepLab model objects |
| `labelDefinitions.mat` | Pixel-label definitions and category information |

The training dataset contains 63 images and 63 corresponding masks.

## 6. Requirements and Dependencies

The project was developed and tested using MATLAB R2025b.

### Required MATLAB Products

- MATLAB
- Computer Vision Toolbox
- Deep Learning Toolbox
- Image Processing Toolbox

### Required Model Add-ons

- Automated Visual Inspection Library for Computer Vision, including YOLOX functionality.
- Image Processing Toolbox Model for Segment Anything Model.

The pretrained models require their corresponding MATLAB model support packages.

The pipeline also uses MATLAB video processing, semantic segmentation, Ground Truth, and Video Labeler functionality.

**Note:** Add-on availability and naming may vary across MATLAB releases. Verify the required products and support packages in MATLAB R2025b before running the project.

### Useful Documentation

- [Computer Vision Toolbox](https://www.mathworks.com/products/computer-vision.html)
- [Deep Learning Toolbox](https://www.mathworks.com/products/deep-learning.html)
- [Image Processing Toolbox](https://www.mathworks.com/products/image.html)
- [YOLOX Object Detection](https://www.mathworks.com/help/vision/ug/getting-started-with-object-detection-using-deep-learning.html)
- [Segment Anything Model](https://www.mathworks.com/help/images/getting-started-with-segment-anything-model.html)
- [MATLAB Video Labeler](https://www.mathworks.com/help/vision/ug/get-started-with-the-video-labeler.html)

## 7. Installation and Setup

### Step 1: Clone the Repository

Install Git and Git LFS before downloading the repository.

```bash
git lfs install

git clone https://github.com/vernayamgupta3-creator/-203-Automatically-Segment-and-Label-Objects-in-Video.git
```

Enter the repository:

```bash
cd -203-Automatically-Segment-and-Label-Objects-in-Video
```

Download the model and other large files:

```bash
git lfs pull
```

The pretrained models and large result files are stored using Git LFS.

### Step 2: Install MATLAB Dependencies

Open MATLAB R2025b and install the required toolboxes and model add-ons.

Verify that the following files are available:

```text
01_Original_Models/Final_Models.mat
01_Original_Models/labelDefinitions.mat
```

### Step 3: Open the Project

Open the repository folder in MATLAB.

The scripts use project-relative paths to locate the models, label definitions, input data, and output directories.

No manual modification of local file paths should be necessary.

## 8. How to Run the Project

### Main Segmentation and Tracking Pipeline

Open:

```text
03_Training_Code/FINAL_TRAFFIC_PIPELINE_TEST.m
```

Run the script.

The pipeline will:

1. Load the pretrained YOLOX, SAM, and DeepLab models.
2. Load the pixel-label definitions.
3. Ask you to select an input traffic video.
4. Process the video frames.
5. Detect traffic objects using YOLOX.
6. Generate object masks using SAM.
7. Perform semantic segmentation using DeepLab.
8. Combine the results into a unified pixel-label map.
9. Maintain vehicle identities through tracking.
10. Save segmentation masks, tracking data, visualization videos, and MATLAB Ground Truth data.

For a demonstration, select:

```text
data/sample/download7.mp4
```

### MATLAB Video Labeler Automation

## Video Labeler Automation

The project includes a custom MATLAB Video Labeler automation algorithm that enables automated pixel-level annotation of traffic videos.

**Implementation:** `+vision/+labeler/TrafficSegmentationAutomation.m`

### Features
- Integrates YOLOX, Segment Anything Model (SAM), and DeepLab.
- Supports nine pixel-label classes: Road, Footpath, Building, Tree, Pole, Vehicle, Pedestrian, TrafficLight, and Fence.
- Performs semantic segmentation and object detection.
- Uses Kalman filtering and Hungarian assignment for vehicle tracking.
- Generates categorical pixel-label matrices compatible with MATLAB Video Labeler.
- Exports vehicle tracking information as a CSV file.

### How to Run

1. Open MATLAB Video Labeler.
2. Load the traffic video.
3. Create the nine required pixel-label definitions.
4. Navigate to **Select Algorithm → Add Algorithm**.
5. Select `TrafficSegmentationAutomation.m`.
6. Choose the automation algorithm and click **Automate**.
7. Review the generated segmentation labels.

### Verification

The custom automation algorithm was tested successfully in MATLAB Video Labeler. Segmentation output was visually verified, and vehicle tracking data was successfully exported.

### Automation Screenshot

![MATLAB Video Labeler Automation](07_Test_Results/VideoLabeler_Automation.png)
### Generated Outputs

Results are saved under:

```text
07_Test_Results/
```

The output workflow generates:

| Output | Description |
|---|---|
| Pixel-label PNG files | Indexed segmentation masks |
| Processed video | Video with vehicle tracking visualization |
| Masked video | Color visualization of segmentation |
| Ground Truth MAT file | MATLAB-compatible annotation data |
| Tracking CSV | Vehicle tracking records and IDs |
| Pipeline settings MAT file | Saved pipeline configuration |

Exact output filenames are generated using the selected input video's name.

### Training Pipeline

The repository also includes:

```text
03_Training_Code/train_traffic_v2.m
```

This script provides the semantic segmentation training workflow using the included image and mask dataset.

Training is separate from the normal inference workflow.

## 9. Dataset and Sample Video

The repository contains:

- 63 training images.
- 63 corresponding pixel-label masks.
- Nine target segmentation categories.
- One short sample traffic video for testing.

### Sample Video Specifications

| Property | Value |
|---|---|
| File | `download7.mp4` |
| Duration | 5.18 seconds |
| Resolution | 1920 × 1080 |
| Frame rate | 30 FPS |
| File size | Approximately 6.03 MB |
| Source | AI-generated using Canva |

**Sample video disclaimer:** The included sample video was AI-generated using Canva and is provided exclusively for testing and demonstration purposes.

## 10. Results and Evaluation

The project has been tested through segmentation, video processing, MATLAB Video Labeler automation, Ground Truth generation, and vehicle tracking workflows.

### Segmentation Evaluation

The segmentation model was evaluated using 63 annotated image and mask pairs.

| Metric | Result |
|---|---:|
| Overall Pixel Accuracy | 95.78% |
| Mean Intersection over Union (mIoU) | 87.85% |

#### Class-wise IoU

| Category | IoU |
|---|---:|
| Road | 95.486% |
| Footpath | 85.695% |
| Building | 88.627% |
| Tree | 95.648% |
| Pole | 77.706% |
| Vehicle | 98.231% |
| Pedestrian | 89.431% |
| TrafficLight | 96.437% |
| Fence | 63.964% |

Evaluation results are available in:

```text
07_Test_Results/Segmentation_IoU_Results.csv
07_Test_Results/Segmentation_Evaluation.mat
```

These metrics describe the evaluated annotated dataset and should not be interpreted as guaranteed performance on every traffic video.

### Vehicle Tracking Results

One full-video experiment produced the following results:

| Metric | Result |
|---|---:|
| Frames processed | 155 |
| Total detections | 1,075 |
| Tracking records | 818 |
| Unique vehicle IDs | 10 |
| Frames covered | 155 |

These measurements describe one tracking experiment. Detection counts and tracking records represent different quantities and should not be treated as interchangeable.

### Video Labeler Automation and Time Comparison

The custom automation algorithm was tested on a 155-frame video.

A separate ten-frame comparison produced:

| Metric | Result |
|---|---:|
| Manual annotation time | 28 min 25 sec |
| Automated processing time | 21.41 sec |
| Time saved | 28 min 3.59 sec |
| Estimated time reduction | 98.74% |
| Approximate speed improvement | 79.6× |

**Measurement note:** The manual annotation time is a user-provided estimate, while the automated processing time was measured during execution. The comparison is illustrative and is not a controlled benchmark.

### Ground Truth Validation

The generated MATLAB Ground Truth dataset was checked for completeness.

| Validation | Result |
|---|---:|
| Frames processed | 155 |
| Valid segmentation masks | 155 |
| Missing masks | 0 |
| Mask resolution | 1080 × 1920 |
| Pixel-label categories | 9 |

All 155 masks were validated for availability and image dimensions.

### Final Demonstration

The approved comparison video displays the original traffic video alongside the processed output with vehicle tracking visualization.

**[View Original vs. Processed Demonstration](07_Test_Results/download7_Results/Original_vs_Processed.mp4)**

Additional outputs:

- [Masked Segmentation Video](07_Test_Results/download7_Results/download7_MaskedVideo.mp4)
- [Processed Tracking Video](07_Test_Results/download7_Results/video_download7_ProcessedVideo.mp4)

### Evaluation Transparency

Automatically generated masks should be reviewed before being treated as verified ground-truth annotations.

Segmentation metrics, tracking measurements, and processing-time comparisons describe their respective experiments and are not interchangeable performance measures.

## 11. Generative AI and Development Disclosure

Generative AI tools were used as supporting tools during development for technical explanations, debugging assistance, exploring implementation alternatives, code review, and documentation.

AI-generated suggestions were reviewed and selectively adapted during development. The project author remains responsible for understanding, testing, and verifying the submitted implementation and its results.

The included sample video was independently identified as AI-generated content created using Canva. It is used only as synthetic test data.

This disclosure is provided in accordance with the [MathWorks Generative AI Guidelines](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/wiki/Generative-AI-Guidelines).

## 12. Limitations

- Segmentation quality depends on the pretrained models and input video conditions.
- Automatically generated masks may contain classification or boundary errors.
- Vehicle tracking can be affected by occlusion, missed detections, and changes in object appearance.
- Tracking IDs are experimental and are not guaranteed to remain consistent in every scene.
- Generated annotations should be reviewed before use as verified ground truth.
- Evaluation results are based on the included annotated dataset and tested video experiments.

## 13. References and Resources

- [MathWorks MATLAB and Simulink Challenge Project Hub](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub)
- [Submission Instructions and Repository Guidelines](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/wiki/Submission-Instructions-&-Project-Repository-Guidelines)
- [Generative AI Guidelines](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/wiki/Generative-AI-Guidelines)
- [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/abs/2107.08430)
- [Segment Anything](https://arxiv.org/abs/2304.02643)
- [DeepLab: Semantic Image Segmentation](https://arxiv.org/abs/1606.00915)

## 14. License

See the [LICENSE](LICENSE) file for the licensing terms of this repository.

---

**Project Repository:** [Automatically Segment and Label Objects in Video](https://github.com/vernayamgupta3-creator/-203-Automatically-Segment-and-Label-Objects-in-Video)

Developed using MATLAB as part of the MathWorks MATLAB and Simulink Challenge Project Hub.
