
# Model Evaluation Protocol

## 1. Objective

Evaluate the U-Net model's ability to identify land-cover categories in satellite imagery.

## 2. Evaluation Dataset

Use a held-out validation or test dataset that was not used during model training.

Where possible, separate training and evaluation data geographically to reduce spatial leakage.

## 3. Evaluation Metrics

### Pixel Accuracy

Measures the percentage of correctly classified pixels.

### Intersection over Union (IoU)

Measures the overlap between predicted and ground-truth regions.

### Mean IoU (mIoU)

Calculates the average IoU across evaluated classes.

### Dice Coefficient

Measures the similarity between predicted and reference masks.

### Confusion Matrix

Shows how frequently each actual class is predicted as another class.

## 4. Per-Class Evaluation

Report performance separately for:

| Class ID | Class |
|---|---|
| 0 | Background |
| 1 | Water |
| 2 | Vegetation |
| 3 | Buildings |
| 4 | Bare land |

## 5. Visual Evaluation

Inspect:
- Original satellite images.
- Ground-truth masks.
- Predicted masks.
- Prediction overlays.
- Areas with incorrect classification.

## 6. Error Analysis

Investigate:
- Confusion between similar land-cover classes.
- Small object detection failures.
- Boundary inaccuracies.
- Class imbalance.
- Performance differences across geographic regions.

## 7. Model Comparison

When testing alternative models, use the same evaluation dataset and comparable preprocessing procedures.

Record model configuration, training settings, and evaluation metrics.

## 8. Reporting Template

| Metric | Result |
|---|---|
| Pixel Accuracy | Not measured |
| Mean IoU | Not measured |
| Mean Dice | Not measured |
| Evaluation Samples | Not measured |

## 9. Reporting Standards

Never invent model accuracy or performance values.

Clearly state the dataset, evaluation split, class mapping, and limitations alongside reported results.

## 10. Current Status

Evaluation procedures are documented. Actual model evaluation requires a selected dataset and a trained checkpoint.
