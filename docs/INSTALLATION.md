# Installation and Setup Guide

## 1. Overview

This guide explains how to prepare the MATLAB environment and configure the Automatic Traffic Video Segmentation Pipeline.

## 2. Prerequisites

Before starting, ensure that the following software is installed:

- MATLAB R2025b Update 7
- Deep Learning Toolbox
- Computer Vision Toolbox
- Image Processing Toolbox

A compatible GPU is recommended for improved deep-learning inference performance.

## 3. Clone the Repository

Open MATLAB and execute:

```matlab
cd('C:\Users\HP\Downloads');

system(['git clone https://github.com/' ...
    'vernayamgupta3-creator/' ...
    '-203-Automatically-Segment-and-Label-Objects-in-Video.git']);
```

Alternatively, download the repository as a ZIP file from GitHub and extract it.

## 4. Configure the Model Files

The trained models are required to run the pipeline.

Place the model file in:

```text
FINAL_SUBMISSION/
└── Final_Models.mat
```

The MAT-file must contain these variables:

```text
yoloxDetector
sam
camvidNet
```

These represent:

- YOLOX object detector
- Segment Anything Model (SAM)
- DeepLab semantic segmentation network

**Important:** The trained model file is not included in the public repository. It must be obtained separately.

## 5. Configure Label Definitions

The pipeline requires:

```text
VideoLabelingProject1000/
└── GroundTruthProject/
    └── labelDefinitions.mat
```

This file contains the label definitions used to construct the MATLAB Ground Truth dataset.

Preserve this directory structure.

## 6. Verify the Project Structure

The project should contain:

```text
-203-Automatically-Segment-and-Label-Objects-in-Video/
│
├── Final_Traffic_Segmentation_Pipeline.m
├── README.md
├── .gitignore
│
├── FINAL_SUBMISSION/
│   └── Final_Models.mat
│
├── VideoLabelingProject1000/
│   └── GroundTruthProject/
│       └── labelDefinitions.mat
│
└── docs/
    ├── PROJECT_OVERVIEW.md
    ├── SYSTEM_ARCHITECTURE.md
    ├── REQUIREMENTS.md
    ├── INSTALLATION.md
    ├── HOW_TO_USE.md
    ├── OUTPUTS_AND_RESULTS.md
    └── LIMITATIONS_AND_FUTURE_WORK.md
```

Some generated output folders are created when the pipeline runs.

## 7. Open the Project in MATLAB

Set the repository directory as the MATLAB Current Folder:

```matlab
cd('C:\Users\HP\Downloads\-203-Automatically-Segment-and-Label-Objects-in-Video');
```

Verify that the required model file exists:

```matlab
isfile(fullfile(pwd,'FINAL_SUBMISSION','Final_Models.mat'))
```

The expected result is:

```text
ans =

  logical

   1
```

## 8. Check Required MATLAB Toolboxes

Run:

```matlab
ver
```

Confirm that the required toolboxes are installed and licensed.

## 9. Installation Verification

Before running the pipeline, verify:

- MATLAB is installed and working.
- Required toolboxes are available.
- `Final_Models.mat` exists.
- The required model variables are present.
- `labelDefinitions.mat` exists.
- The repository is the current MATLAB folder.

## 10. Next Step

After completing the setup, follow the instructions in:

`HOW_TO_USE.md`

This guide explains how to execute the pipeline and generate the segmentation outputs.