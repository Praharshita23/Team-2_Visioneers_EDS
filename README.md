# What Makes an Online Visitor Actually Buy?
## Explainable Purchase Intent Prediction

A Comparative Machine Learning Study of Online Shopping Sessions

## Overview

This project explores how machine learning can predict whether an online visitor will complete a purchase based on their browsing behaviour and session-level attributes.

Using the **Online Shoppers Purchasing Intention Dataset** from the UCI Machine Learning Repository, the project compares multiple classification algorithms, evaluates their performance, and investigates the factors influencing purchase predictions through feature importance and SHAP-based explainability.

The study also examines the effects of class imbalance, feature selection, and decision-threshold adjustments on model performance.

## Research Objectives

- Analyse purchasing and non-purchasing session patterns.
- Identify behavioural and contextual factors associated with online purchases.
- Compare multiple machine learning classification models.
- Evaluate models using metrics beyond accuracy.
- Investigate the impact of `PageValues` and duration-related features.
- Interpret model predictions using feature importance and SHAP.

## Dataset

**Dataset:** [Online Shoppers Purchasing Intention Dataset – UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention)

The original dataset contains 12,330 records and 18 attributes.

After removing 125 duplicate records, the cleaned dataset contains:

| Description | Value |
|---|---:|
| Original records | 12,330 |
| Duplicate records removed | 125 |
| Cleaned records | 12,205 |
| Total attributes | 18 |
| Purchase sessions | 1,908 |
| Non-purchase sessions | 10,297 |
| Purchase rate | 15.63% |

### Important Features

- Administrative – Administrative pages visited.
- Administrative_Duration – Time spent on administrative pages.
- Informational – Informational pages visited.
- ProductRelated – Product-related pages visited.
- ProductRelated_Duration – Time spent on product-related pages.
- BounceRates – Bounce rate of the session.
- ExitRates – Exit rate of the session.
- PageValues – Value associated with pages.
- SpecialDay – Closeness to special shopping days.
- Month – Month of the session.
- VisitorType – Type of visitor.
- Weekend – Whether the session occurred on a weekend.

**Target variable:** `Revenue`

- `1` – Purchase completed.
- `0` – No purchase.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SHAP
- Google Colab

## Methodology

### 1. Data Preprocessing

- Removed duplicate records.
- Checked for missing values.
- Performed an 80:20 stratified train-test split.
- Standardized numerical features where appropriate.
- Applied one-hot encoding to categorical features.
- Used `ColumnTransformer` and machine learning pipelines to avoid fitting preprocessing transformations on test data.

### 2. Machine Learning Models

The following models were implemented and evaluated:

1. Dummy Classifier – Majority-class baseline.
2. Logistic Regression – With balanced class weights.
3. Decision Tree Classifier.
4. Random Forest Classifier.
5. Gradient Boosting Classifier.

### 3. Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Precision–Recall Curve

Since the dataset is imbalanced, particular attention was given to recall and F1-score rather than accuracy alone.

## Experimental Analysis

The project includes the following experiments:

**Experiment 1: Exploratory Data Analysis**

Analysed purchase distribution, visitor behaviour, browsing patterns, bounce rates, exit rates, and monthly purchasing trends.

**Experiment 2: Model Comparison**

Compared five classification approaches using a stratified train-test split.

**Experiment 3: Cross-Validation**

Performed five-fold stratified cross-validation to examine model performance across different training folds.

**Experiment 4: PageValues Sensitivity Analysis**

Investigated how including `PageValues` affects Random Forest performance. This feature was excluded from the primary comparison because it may be closely associated with conversion and may not be available at prediction time.

**Experiment 5: Duration Feature Ablation**

Removed duration-related variables to investigate their contribution to model performance.

**Experiment 6: Threshold Analysis and Explainability**

Examined different Random Forest decision thresholds and interpreted model behaviour using feature importance and SHAP.

## Results

### Primary Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.8435 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.6338 | 0.2664 | **0.7644** | **0.3951** | 0.7500 |
| Decision Tree | 0.7747 | 0.2889 | 0.3010 | 0.2949 | 0.5818 |
| Random Forest | 0.8402 | 0.4459 | 0.0864 | 0.1447 | 0.7708 |
| Gradient Boosting | 0.8415 | **0.4528** | 0.0628 | 0.1103 | **0.7843** |

### Key Findings

- Logistic Regression achieved the highest purchase-class recall and F1-score among the primary models.
- Gradient Boosting achieved the highest ROC-AUC.
- The Dummy Classifier achieved 84.35% accuracy but failed to identify purchase sessions.
- Accuracy alone was therefore insufficient to evaluate model effectiveness.

### Additional Experiments

**PageValues Experiment**

Including `PageValues` in Random Forest produced:

- Accuracy: 0.8988
- Precision: 0.7368
- Recall: 0.5497
- F1-score: 0.6297
- ROC-AUC: 0.9279

**Duration Feature Ablation**

Removing the three duration features resulted in a Random Forest ROC-AUC of 0.7418, compared with 0.7708 in the primary experiment.

**Threshold Analysis**

Reducing the Random Forest decision threshold from 0.5 to 0.3 increased:

- Recall from 0.0942 to 0.3508.
- F1-score from 0.1558 to 0.3622.

This improvement came with a reduction in precision from 0.4500 to 0.3743.

## Explainability and Feature Importance

Random Forest feature importance identified the following influential features:

1. ExitRates
2. ProductRelated_Duration
3. ProductRelated
4. Administrative_Duration
5. BounceRates

SHAP analysis was also used to understand the contribution and direction of individual features in the model's predictions.

The results suggest that browsing activity, navigation patterns, and visitor engagement are useful predictive signals.

These relationships represent predictive associations and do not establish causation.

## Visualizations

The research includes:

- Purchase vs. non-purchase distribution.
- Purchase outcome by visitor type.
- Bounce rate and exit rate comparisons.
- Monthly and weekend purchasing patterns.
- Model performance comparison.
- Confusion matrices.
- ROC curves.
- Precision–Recall curves.
- Five-fold cross-validation comparison.
- Random Forest feature importance.
- SHAP feature importance and beeswarm plots.
- PageValues and duration-feature experiments.
- Random Forest threshold analysis.

## Project Notebook

The complete implementation and experimental analysis are available in Google Colab:

[Open the Google Colab Notebook](https://colab.research.google.com/drive/1fZDZk00accqpFlDz5WaQaTPd3E8MC7jF?usp=sharing)

## Conclusion

This study demonstrates that machine learning can identify useful patterns in online shopping sessions to predict purchase outcomes.

Logistic Regression performed best in terms of purchase-class recall and F1-score among the primary models, while Gradient Boosting achieved the highest ROC-AUC.

The experiments also highlighted the importance of feature availability, duration-related variables, class imbalance, and decision-threshold selection.

The findings are specific to the dataset and should not be interpreted as causal relationships or guaranteed real-world performance.

## Limitations and Future Work

- Evaluate models on additional e-commerce datasets.
- Perform temporal validation.
- Explore probability calibration and cost-sensitive learning.
- Investigate business-driven decision thresholds.
- Develop an interactive purchase-intention prediction application.
- Validate feature availability and monitor model performance before deployment.

## References

1. Sakar, C. O., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. UCI Machine Learning Repository. Online Shoppers Purchasing Intention Dataset. https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention
4. Molnar, C. (2022). Interpretable Machine Learning (2nd ed.). https://christophm.github.io/interpretable-ml-book/

---

**Project:** Explainable Purchase Intent Prediction  
**Domain:** Machine Learning | E-commerce Analytics | Explainable AI  
**Language:** Python
