# Automatically Segment and Label Objects in Video

A MATLAB-based computer vision pipeline that combines YOLOX, Segment Anything Model (SAM), and DeepLab to detect, segment, and label objects in traffic videos.

**Project:** MATLAB Challenge Project #203  
**Domain:** Artificial Intelligence · Computer Vision · Deep Learning  
**Platform:** MATLAB R2025b

[Repository](https://github.com/vernayamgupta3-creator/-203-Automatically-Segment-and-Label-Objects-in-Video) · [MathWorks Challenge Project Hub](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub)

---

## 1. Overview

Creating pixel-level annotations for traffic scenes is a time-consuming task, particularly when working with video data. This project explores an automated approach to generating these annotations by combining object detection, instance segmentation, and semantic segmentation in a single MATLAB workflow.

Instead of relying on one model for every task, the system uses three complementary models:

- **YOLOX** detects relevant traffic objects.
- **Segment Anything Model (SAM)** generates pixel-level masks for detected objects.
- **DeepLab** classifies the surrounding road scene into semantic categories.

Their outputs are combined into a unified nine-class pixel-label representation. The generated annotations can be visualized and used to prepare data for further computer vision and deep learning workflows.

The repository also includes a separate experimental pipeline for persistent vehicle tracking.

## 2. Key Features

- Automated processing of traffic videos.
- Deep-learning-based object detection using YOLOX.
- Object-level segmentation using SAM.
- Semantic road-scene segmentation using DeepLab.
- Fusion of object and scene segmentation results.
- Nine-class indexed pixel-label mask generation.
- Color-coded segmentation visualization.
- Export of processed video and segmentation masks.
- MATLAB Ground Truth dataset generation.
- Integration with MATLAB Video Labeler.
- Separate experimental persistent vehicle tracking implementation.
- A sample video included for testing the pipeline.

## 3. System Architecture

The pipeline combines three models to represent both the road environment and individual traffic objects.

```text
                  INPUT TRAFFIC VIDEO
                           |
                           v
                    VIDEO PROCESSING
                    Frame Sampling
                           |
              +------------+------------+
              |                         |
              v                         v
         YOLOX DETECTOR              DeepLab
         Object Detection       Semantic Segmentation
              |                         |
              v                         v
       Detected Objects           Scene Labels
              |
              v
             SAM
      Instance Segmentation
              |
              +------------+
                           |
                           v
                     MASK FUSION
                           |
                           v
                 NINE-CLASS LABEL MAP
                           |
              +------------+------------+
              |            |            |
              v            v            v
          PNG MASKS    MASKED VIDEO   GROUND TRUTH
                                         |
                                         v
                                  MATLAB VIDEO LABELER
```

### Role of each model

| Model | Responsibility |
|---|---|
| YOLOX | Detects relevant objects in traffic frames |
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

Background is represented separately by pixel value 0.

## 5. Repository Structure

```text
.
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
│   ├── FINAL_TRAFFIC_PIPELINE_TRACKING.m
│   └── train_traffic_v2.m
│
├── data/
│   └── sample/
│       └── download.mp4
│
├── .gitattributes
├── .gitignore
├── LICENSE
└── README.md
```

### Main files

| File | Purpose |
|---|---|
| `FINAL_TRAFFIC_PIPELINE_TEST.m` | Main segmentation and annotation pipeline |
| `FINAL_TRAFFIC_PIPELINE_TRACKING.m` | Experimental segmentation and persistent vehicle tracking |
| `train_traffic_v2.m` | Semantic segmentation training pipeline |
| `Final_Models.mat` | YOLOX, SAM and DeepLab model objects |
| `labelDefinitions.mat` | Pixel-label definitions and category information |

The training dataset contains 63 image and mask pairs.

## 6. Requirements and Dependencies

The project was developed and tested using MATLAB R2025b.

### Required MATLAB products

- MATLAB
- Computer Vision Toolbox
- Deep Learning Toolbox
- Image Processing Toolbox

### Required model add-ons

- Automated Visual Inspection Library for Computer Vision, including the YOLOX functionality for MATLAB R2025b.
- Image Processing Toolbox Model for Segment Anything Model.

The pretrained YOLOX and SAM model functionality requires the corresponding model support packages. Install the required add-ons through MATLAB Add-On Explorer.

The main pipeline also uses MATLAB video processing, semantic segmentation, Ground Truth and Video Labeler functionality.

**Note:** Add-on availability and naming can vary across MATLAB releases. The requirements above should be checked against the installed R2025b environment before running the project.

Useful documentation:

- [Computer Vision Toolbox](https://www.mathworks.com/products/computer-vision.html)
- [Deep Learning Toolbox](https://www.mathworks.com/products/deep-learning.html)
- [Image Processing Toolbox](https://www.mathworks.com/products/image.html)
- [YOLOX Object Detection](https://www.mathworks.com/help/vision/ug/getting-started-with-object-detection-using-deep-learning.html)
- [Segment Anything Model](https://www.mathworks.com/help/images/getting-started-with-segment-anything-model.html)
- [MATLAB Video Labeler](https://www.mathworks.com/help/vision/ug/get-started-with-the-video-labeler.html)

## 7. Installation and Setup

### Step 1: Clone the repository

Install Git and Git LFS before downloading the repository.

```bash
git lfs install

git clone https://github.com/vernayamgupta3-creator/-203-Automatically-Segment-and-Label-Objects-in-Video.git
```

Enter the repository:

```bash
cd -203-Automatically-Segment-and-Label-Objects-in-Video
```

Download the model files:

```bash
git lfs pull
```

The pretrained models are stored using Git LFS because of their file size.

### Step 2: Install MATLAB dependencies

Open MATLAB R2025b and install the required toolboxes and model add-ons listed above.

Ensure that the model files have downloaded correctly and that the following files are available:

```text
01_Original_Models/Final_Models.mat
01_Original_Models/labelDefinitions.mat
```

### Step 3: Open the project

Open the repository folder in MATLAB.

The scripts use project-relative paths to locate the models, label definitions and output directories.

No manual modification of local file paths should be necessary.

## 8. How to Run the Project

### Main segmentation pipeline

Open:

```text
03_Training_Code/FINAL_TRAFFIC_PIPELINE_TEST.m
```

Run the script.

The pipeline will:

1. Load the pretrained YOLOX, SAM and DeepLab models.
2. Load the pixel-label definitions.
3. Ask you to select an input traffic video.
4. Sample and process the video frames.
5. Detect traffic objects using YOLOX.
6. Generate object masks using SAM.
7. Perform semantic segmentation using DeepLab.
8. Combine the results into a unified pixel-label map.
9. Save segmentation masks and visualization videos.
10. Generate MATLAB Ground Truth data and open the Video Labeler workflow.

For a quick demonstration, select:

```text
data/sample/download.mp4
```

The main pipeline samples video frames at one-second intervals.

### Generated outputs

The results are saved under:

```text
07_Test_Results/
```

For each processed video, the pipeline generates:

| Output | Description |
|---|---|
| Pixel-label PNG files | Indexed segmentation masks |
| Processed video | Sampled video frames |
| Masked video | Color visualization of segmentation |
| Ground Truth MAT file | MATLAB-compatible annotation data |
| Pipeline settings MAT file | Saved pipeline configuration |

Exact output filenames are generated using the selected input video's name.

### Experimental vehicle tracking

The repository also contains:

```text
03_Training_Code/FINAL_TRAFFIC_PIPELINE_TRACKING.m
```

This is a separate experimental pipeline that combines segmentation with persistent vehicle ID assignment.

It is not required to run the main segmentation pipeline.

### Training pipeline

The repository includes:

```text
03_Training_Code/train_traffic_v2.m
```

This script provides the training workflow for the semantic segmentation model using the included image and mask dataset.

Training is separate from the normal inference workflow.

## 9. Dataset and Sample Video

The repository contains:

- 63 training images.
- 63 corresponding pixel-label masks.
- Nine target segmentation categories.
- One short sample traffic video for testing.

### Sample video specifications

| Property | Value |
|---|---|
| File | `download.mp4` |
| Duration | 5.18 seconds |
| Resolution | 1920 × 1080 |
| Frame rate | 30 FPS |
| File size | Approximately 6.03 MB |
| Source | AI-generated using Canva |

**Sample video disclaimer:** The included sample video was AI-generated using Canva and is provided exclusively for testing and demonstration purposes. 
## 10. Results and Testing

The project has been tested through video processing, object detection, semantic segmentation, mask generation and experimental vehicle tracking workflows.

### Segmentation pipeline

The main pipeline produces:

- Nine-class indexed pixel-label masks.
- Color-coded segmentation visualizations.
- Processed video outputs.
- MATLAB Ground Truth-compatible annotation data.

The included sample video provides a reproducible input for testing the workflow.

### Experimental vehicle tracking results

One full-video tracking experiment produced the following results:

| Metric | Result |
|---|---:|
| Frames processed | 155 |
| Vehicle detections | 818 |
| Successful track assignments | 808 |
| Unique vehicle IDs | 10 |
| Segmentation masks generated | 155 |

These measurements describe one experimental tracking run. They are not semantic segmentation accuracy scores and should not be interpreted as precision, recall, mean IoU or detection accuracy.

### Evaluation transparency

The project currently reports processing and tracking measurements from the tested runs. It does not claim a verified benchmark-level pixel segmentation accuracy.

Automatically generated masks should be reviewed before being treated as ground-truth annotations for model training or evaluation.

## 11. Generative AI and Development Disclosure

Generative AI tools were used as supporting tools during development for technical explanations, debugging assistance, exploring implementation alternatives, code review and documentation.

AI-generated suggestions were reviewed and selectively adapted during development. The project author remains responsible for understanding, testing and verifying the submitted implementation and its results.

The included sample video was independently identified as AI-generated content created using Canva. It is used only as synthetic test data.

This disclosure is provided in accordance with the [MathWorks Generative AI Guidelines](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/wiki/Generative-AI-Guidelines).

## 12. Limitations

- Segmentation quality depends on the pretrained models and input video conditions.
- Automatically generated masks may contain classification or boundary errors.
- Experimental tracking results are not a substitute for an independent tracking benchmark.
- Generated annotations should be reviewed before use as verified ground truth.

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