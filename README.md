# Tensor-Based Analysis of Temporal Brain Networks for Schizophrenia Classification

Authors: Boldizsár Köves, Borbála Hunyadi

## Overview

This project uses tensor decomposition methods to analyze EEG data and classify subjects as healthy or schizophrenic. EEG recordings are turned into sliding-window correlation (or imaginary coherence) tensors, which are then decomposed (mainly using the LL1 block-term decomposition) to extract per-subject features. These features are used for classification with a k-means based approach, and the results can be inspected numerically and visually, including statistical comparisons between the two groups.

The pipeline consists of four main stages, each with its own main script:

1. Data preprocessing (`data_preprocessing_main.m`)
2. Feature selection (`feature_selection_main.m`)
3. Classification (`schizophrenia_classification_main.m`)
4. Result visualization (`image_generation_main.m`)

## Data

The EEG data used in this project comes from the "Button tone SZ" dataset, available at:

https://www.kaggle.com/datasets/broach/button-tone-sz

Download the dataset and place the extracted contents in a folder named `rawData` in the project's root directory (or change the `input_folder` variable at the top of `data_preprocessing_main.m` to point to a different location).

## Requirements

- MATLAB (tested on MATLAB 2025b)
- Tensorlab (for the tensor decompositions, e.g. `cpd_nls`, `btd_nls`, `fmt`)
- EEGLAB (used for the scalp topography plotting functions, based on EEGLAB `topoplot.m`)

Make sure both toolboxes are added to the MATLAB path before running any of the scripts.

## Project Structure

```
data_preprocessing_main.m          Preprocesses the raw EEG data
feature_selection_main.m           Selects stable features for classification
schizophrenia_classification_main.m Runs the classification pipeline
image_generation_main.m            Produces statistical/visual results
Functions/                         Helper functions used by the main scripts
```

## How to Run

Run the scripts in the following order. Each script adds the `Functions` folder to the path itself, so no manual setup beyond the toolboxes above is required.

### 1. Data preprocessing (`data_preprocessing_main.m`)

- Reads the raw CSV files from the `rawData` folder.
- Builds EEG tensors for two channel/subject configurations:
  - a 21-channel version, using 40 subjects
  - a 9-channel version, using all 81 subjects
- Also builds the demographic mask (healthy vs. schizophrenic) and the electrode position files needed for plotting.
- Saves all outputs to a `PreProcData` folder, which is created automatically if it doesn't exist.


### 2. Feature selection (`feature_selection_main.m`)

- Loads the preprocessed tensors and the demographic mask from `PreProcData`.
- Computes sliding-window correlation matrices (imaginary coherence is available as a commented-out alternative) and runs the LL1 decomposition on them.
- Repeats this process over multiple random subject subsets and multiple decomposition initializations to evaluate the stability of the results, then selects features using a k-means-based procedure.
- Outputs a bar plot showing how often each feature/window was selected across all iterations, which can be used to decide on a fixed set of features for classification.

This script is computationally intensive and uses a parallel pool (`parpool`) by default. Runtime is logged to the command window after each iteration.

### 3. Classification (`schizophrenia_classification_main.m`)

- Loads the preprocessed data again and runs the same correlation + LL1 decomposition pipeline.
- Uses a fixed set of features (predefined in the script) to classify subjects with k-means.
- The predefined features were obtained from a previous run of `feature_selection_main.m`. If you want to use your own selection, manually copy the desired feature/window indices from the feature selection output into the corresponding variables in this script (`C1_K1_comb`, `C1_K2_comb`, etc.).
- Combines the classification results from all feature sets into a distance-based feature vector and runs a second-round classification on it.
- Displays the classification results in tabular form (`visualize_classification_matrix`) and repeats the whole process over several iterations to check stability.

This script also uses a parallel pool by default.

### 4. Visualization (`image_generation_main.m`)

- Loads the 21-channel preprocessed data.
- Runs a single LL1 decomposition per condition and extracts the per-subject temporal factors, split by group (healthy vs. schizophrenic).
- Performs a statistical comparison (with and without Benjamini-Hochberg FDR correction for multiple comparisons) between the two groups for each time window.
- Plots the decomposition components together with the statistically significant windows highlighted on the scalp maps.

## Notes

- All four main scripts are meant to be run independently, but they depend on the outputs of `data_preprocessing_main.m`, so that script needs to be run first.
- Several alternative settings (e.g. using imaginary coherence instead of correlation, using 21 channels instead of 9, or selecting decomposition results differently) are included in the scripts as commented-out code blocks. These can be uncommented to explore alternative pipeline configurations.
- The `Functions` folder contains all helper functions used across the main scripts, including tensor construction and normalization, correlation/coherence computation, decomposition wrappers (CPD, BTD, LL1), clustering and k-means-based classification, and plotting utilities.
