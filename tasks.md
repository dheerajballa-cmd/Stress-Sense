# Project Action Items & Task List

This document details the essential tasks required to align the project's codebase with the claims made in the paper draft and address advisor feedback.

## 1. WESAD Dataset Evaluation
- **Context:** The paper claims 0.912 accuracy on the WESAD dataset, but current code uses a synthetic dataset.
- **Action:** 
  - Download the WESAD dataset from the UCI Machine Learning Repository.
  - Extract the raw physiological signals: EDA, Skin Temperature, and BVP (for HRV).
  - Run the existing preprocessing, feature extraction, and LSTM-TCN pipeline on the WESAD data.
  - Report the actual achieved accuracy and other metrics to reflect real-world performance.

## 2. Majority-Class Baseline Implementation
- **Context:** Advisor specifically requested a majority-class baseline to provide context for model accuracy.
- **Action:** 
  - Count the class distribution across the 484 extracted windows.
  - Compute the baseline accuracy of a naive classifier that *always* predicts the most frequent class.
  - Document this baseline alongside the GSR-Only RF baseline.

## 3. Fix AUC-ROC Computation Bug
- **Context:** Current AUC-ROC is reported as ~0.38 (worse than random), likely due to incorrect metric calculation, while the paper claims 0.894 forecast AUC.
- **Action:** 
  - Debug the `roc_auc_score` call in the training script (`notebooks/03_lstmtcn_training.py` or equivalent source files).
  - Ensure softmax probabilities (not logits or integer class indices) are passed to the metric function.
  - Ensure `multi_class='ovr'` is explicitly set for the 4-class classification task.
  - Retrain/re-evaluate models and update the benchmark tables with corrected AUC metrics.

## 4. Fix Forecast Label Construction
- **Context:** The paper claims prediction 10–15 minutes in advance, but current look-ahead is effectively much shorter (~24 seconds).
- **Action:** 
  - Define a proper forecast target based on the sampling rate (~0.083 Hz).
  - 10 minutes ahead is approximately 50 rows, equating to a look-ahead of ~25 windows.
  - Construct a new label: `forecast_label = 1` if *any* window in the future 25-window range contains high stress (class 2 or 3).
  - Retrain the forecast head and report the true forecast AUC.

## 5. Correct the Butterworth Filter Parameters
- **Context:** The paper claims a 1st-order low-pass filter at 0.05 Hz. The code uses a 2nd-order filter at 0.05 Hz with a 0.083 Hz sampling rate (making the cutoff above the Nyquist frequency, rendering it ineffective).
- **Action:** 
  - Reconcile the sampling rate and filter parameters.
  - Change the filter to 1st-order to match the paper.
  - Adjust the cutoff frequency to a mathematically valid value below the Nyquist frequency of the true sampling rate, or acknowledge the filter's limited utility on the current synthetic sampling rate.

## 6. P-CSI Ablation Study
- **Context:** Table II claims F1 improves from 0.821 to 0.871 with P-CSI, but no code exists to validate this.
- **Action:** 
  - Design a step-by-step experiment: Run intervention tier assignment using *raw* forecast probabilities.
  - Run the assignment again using *P-CSI-smoothed* scores.
  - Compare an independent outcome metric (e.g., false-positive intervention rate or F1 score of stress episode detection), avoiding circular validation where P-CSI is used as its own ground truth.

## 7. INT8 Quantization and Edge Model Profiling
- **Context:** Paper claims 45 ms inference and 112 KB RAM on an ESP32-C3, but there is no edge deployment or quantization code.
- **Action:** 
  - Export the PyTorch model to ONNX or TFLite format.
  - Apply INT8 post-training quantization.
  - Report the resulting quantized file size.
  - Measure and report the accuracy of the INT8 model vs the FP32 model on the test set.
  - *Note:* State clearly that actual edge deployment (ESP32) is future work, reporting only desktop-simulated quantized metrics.

## 8. Threshold Sensitivity Analysis for JITAI
- **Context:** Hardcoded thresholds (0.5/1.0/2.0) are used without justification, whereas the paper discusses threshold sensitivity (0.4/0.7).
- **Action:** 
  - Sweep the intervention thresholds across a predefined range.
  - Plot the number of interventions triggered at each threshold level against the test dataset.
  - Use this plot (similar to Fig. 7 in the draft) to empirically justify the selected operational thresholds.

## 9. Contemporary Literature Comparison Table
- **Context:** Table III compares against outdated papers (2014, 2018).
- **Action:** 
  - Conduct a brief literature search for recent papers (2020+) that evaluate stress classification on the WESAD dataset (binary or 4-class).
  - Add these to the benchmark comparison table.
  - Ensure the comparison is "like-for-like" once the WESAD evaluation (Task 1) is complete.

## 10. Document Class Distribution
- **Context:** The dataset class distribution is not reported, making it hard to interpret performance metrics.
- **Action:** 
  - Add a table to the README and the paper showing the exact count and percentage of windows that fall into each of the 4 classes (Normal, Low, High, V.High).
