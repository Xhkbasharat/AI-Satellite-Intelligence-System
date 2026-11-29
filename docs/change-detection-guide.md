
# Satellite Image Change Detection Guide

## 1. Overview

Change detection identifies differences between satellite images acquired at different times.

Potential applications include:

- Deforestation monitoring
- Flood extent assessment
- Urban expansion analysis
- Land-cover change monitoring
- Environmental observation

## 2. Processing Workflow

```mermaid
flowchart TD
    A[Earlier Satellite Image] --> C[Image Alignment]
    B[Later Satellite Image] --> C
    C --> D[Radiometric Harmonization]
    D --> E[Image Comparison]
    E --> F[Change Mask]
    F --> G[Geospatial Analysis]
    G --> H[Visualization]
```

## 3. Image Requirements

For meaningful comparisons, images should have:

- Matching geographic coverage.
- Compatible spatial resolution.
- Consistent coordinate reference systems.
- Accurate spatial co-registration.
- Comparable spectral bands.
- Appropriate atmospheric and radiometric corrections.

## 4. Current Implementation

The current `src/change_detection.py` module provides a pixel-level difference baseline.

It compares image pixel values and identifies differences exceeding a configured threshold.

This method is useful for basic experiments but is sensitive to:
- Shadows
- Clouds
- Seasonal vegetation changes
- Lighting differences
- Sensor differences
- Image misalignment

## 5. Change Percentage

A basic change percentage can be calculated as:

```text
Change Percentage =
(Number of Changed Pixels / Total Pixels) × 100
```

This represents the percentage of pixels flagged by the comparison algorithm. It does not automatically represent the percentage of land that physically changed.

## 6. Geospatial Change Area

To estimate affected area:

1. Generate a change mask.
2. Verify that it matches the source raster grid.
3. Use the correct coordinate reference system.
4. Calculate pixel area using an appropriate projected CRS.
5. Sum the area of changed pixels.

## 7. Validation

Compare detected changes with:
- Reference imagery
- Manually reviewed change masks
- Independent geographic information
- Verified historical records

## 8. Future Improvements

- Automatic image co-registration
- Cloud and shadow masking
- Spectral change indices
- Multi-temporal deep learning
- Object-based change detection
- Geographic change maps

## 9. Important Limitation

A difference between two satellite images is not necessarily a real land-cover change. Scientific interpretation requires suitable preprocessing, alignment, and independent validation.
