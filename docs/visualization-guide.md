
# Satellite Visualization Guide

## 1. Overview

Visualization transforms model predictions and image-processing results into understandable visual outputs.

The project uses NumPy, Matplotlib, OpenCV, and Plotly.

## 2. Segmentation Visualization

The segmentation module assigns a color to each predicted class.

| Class ID | Class | Suggested Color |
|---|---|---|
| 0 | Background | Dark gray |
| 1 | Water | Blue |
| 2 | Vegetation | Green |
| 3 | Buildings | Red |
| 4 | Bare land | Yellow |

## 3. Image Overlay

An overlay combines the original satellite image with the segmentation mask.

This allows users to inspect predicted land-cover regions in their original geographic context.

## 4. Change Detection Visualization

The change-detection module can generate a binary mask:

- Changed pixels
- Unchanged pixels

These outputs should be interpreted as pixel differences unless the comparison has been independently validated as actual land-cover change.

## 5. Class Distribution

Class distribution visualizations summarize the number or proportion of pixels assigned to each segmentation category.

These summaries can help identify:
- Dominant land-cover categories
- Rare classes
- Potential class imbalance
- Unusual prediction patterns

## 6. Geospatial Visualization

Future visualization improvements may include:
- Interactive geographic maps
- GeoJSON overlays
- Change-area summaries
- Geographic comparison tools

## 7. Main Implementation

Visualization utilities are located in:

`src/visualization.py`

## 8. Quality Considerations

- Use consistent class colors.
- Include clear legends.
- Preserve image dimensions.
- Distinguish predictions from reference labels.
- Avoid presenting unvalidated predictions as confirmed geographic facts.
