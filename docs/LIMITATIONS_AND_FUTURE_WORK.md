# Limitations and Future Work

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

## 3. Future Improvements

### 3.1 Adaptive Frame Sampling

Replace fixed one-second sampling with adaptive sampling based on:
- Object movement.
- Scene changes.
- Traffic density.
- Important events.

### 3.2 Object Tracking

Integrate an object-tracking algorithm to maintain object identities across frames.

This could improve consistency when following vehicles and pedestrians.

### 3.3 Temporal Segmentation

Explore video-based segmentation and mask propagation to improve consistency across frames.

### 3.4 Model Optimization

Investigate:
- GPU acceleration.
- Model optimization.
- Batch processing.
- Efficient image preprocessing.
- Reduced memory consumption.

### 3.5 Expanded Traffic Categories

Extend the label set to include additional road users and traffic elements, such as:
- Bicycles.
- Buses.
- Traffic signs.
- Road markings.
- Emergency vehicles.

Additional categories would require suitable model support and label definitions.

### 3.6 Quantitative Evaluation

Evaluate segmentation performance using annotated reference datasets.

Potential metrics include:
- Mean Intersection over Union (mIoU).
- Dice coefficient.
- Precision.
- Recall.
- Detection mean Average Precision (mAP).

### 3.7 Automated Quality Assessment

Introduce quality checks to identify:
- Empty masks.
- Missing detections.
- Invalid class IDs.
- Incorrect frame-mask associations.
- Incomplete output generation.

## 4. Research and Development Opportunities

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

Future work can focus on temporal consistency, quantitative evaluation, model optimization, and expanded traffic-scene understanding.