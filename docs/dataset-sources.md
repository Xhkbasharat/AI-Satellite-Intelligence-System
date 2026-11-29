
# Satellite Dataset Sources

This document tracks potential public datasets for the AI Satellite Intelligence System.

## 1. LoveDA Dataset

**Name:** LoveDA — Land-cover Dataset for Domain Adaptive Semantic Segmentation

**Purpose:** Urban and rural land-cover segmentation.

**Classes:** Seven land-cover categories, including buildings, roads, water, barren land, forests, and agriculture.

**Research relevance:** Useful for studying land-cover segmentation and geographic domain adaptation.

**Dataset information:** https://github.com/Junjue-Wang/LoveDA

**Compatibility:** Requires a deliberate mapping from the original seven categories to this project's current five-class convention, or an update to the model configuration.

## 2. DeepGlobe Land Cover Dataset

**Purpose:** Satellite land-cover classification and segmentation.

**Classes:** Seven categories, including urban, agriculture, rangeland, forest, water, barren land, and unknown.

**Dataset information:** https://deepglobe.org/

**Compatibility:** Requires label mapping and verification of the original mask encoding.

## 3. LandCover.ai

**Purpose:** Aerial imagery segmentation.

**Classes:** Buildings, woodland, water, and roads.

**Dataset information:** https://landcover.ai/

**Compatibility:** Potentially suitable for a smaller segmentation experiment, but its classes do not directly match the current five-class configuration.

## 4. Dataset Selection Criteria

Before selecting a dataset, evaluate:

- License and permitted usage.
- Image resolution and sensor characteristics.
- Geographic coverage.
- Number of labeled images.
- Segmentation mask format.
- Class definitions.
- Training and validation partitions.

## 5. Recommended Next Step

Select one dataset and document its original class IDs.

Create a verified mapping before converting masks to the model's configured labels.

Do not combine datasets with incompatible label definitions without a carefully designed harmonization process.

## 6. Current Status

<badge color="warning">Dataset not selected</badge>

These are candidate sources, not datasets already downloaded or integrated into the project.
