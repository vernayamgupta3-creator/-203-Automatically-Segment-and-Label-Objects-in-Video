# Limitations 

## 1. Overview

The Automatic Traffic Video Segmentation Pipeline combines object detection, promptable segmentation, and semantic segmentation to automate traffic-scene annotation.

Although the pipeline successfully demonstrates an end-to-end workflow, several limitations provide opportunities for further development.

## 2. Current Limitations

### 2.1 Frame Sampling

The current implementation samples one frame per second.

This reduces computational requirements but may miss:
- Fast-moving objects.
- Short-duration events.
- Important changes between sampled frames.

### 2.2 Object Detection Dependence

The quality of vehicle, pedestrian, and traffic-light segmentation depends on YOLOX detection results.

Missed detections can result in missing object masks.

Incorrect detections may also affect the final segmentation.

### 2.3 SAM Mask Generation

SAM generates object masks based on the prompts supplied by the detection stage.

Its output depends on the quality and accuracy of those prompts.

### 2.4 Semantic Segmentation Limitations

DeepLab predictions may be affected by:
- Poor lighting.
- Shadows.
- Weather conditions.
- Occlusion.
- Unusual camera viewpoints.
- Differences between training and testing environments.

### 2.5 Model Compatibility

The pipeline depends on compatible trained model files and MATLAB toolboxes.

The model MAT-file must contain the expected variables and compatible model objects.

### 2.6 Computational Requirements

Deep-learning inference can require substantial memory and processing resources.

Performance depends on the available hardware, input resolution, and model configuration.

### 2.7 Temporal Consistency

The current implementation processes sampled frames independently.

It does not implement a dedicated object-tracking or temporal mask-propagation mechanism.

Consequently, segmentation results may vary between consecutive sampled frames.


## 3. Research and Development Opportunities

The hybrid architecture provides a foundation for investigating how different deep-learning models can complement one another.

Further research could explore:
- Detection-guided segmentation.
- Semantic and instance segmentation fusion.
- Temporal consistency.
- Automated annotation quality assessment.
- Human-in-the-loop dataset refinement.

## 5. Conclusion

The current project establishes a functional MATLAB-based traffic-video segmentation and labeling workflow.

Its modular architecture allows individual components to be improved without redesigning the entire pipeline.

