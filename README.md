# Heart Disease Prediction Model

A comprehensive machine learning analysis and comparison study predicting the occurrence of heart disease using multiple classification algorithms.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-completed-brightgreen)

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset Description](#dataset-description)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Key Findings](#key-findings)
- [Future Improvements](#future-improvements)

## 🎯 Overview

This project builds and compares three machine learning algorithms to predict the presence of heart disease based on patient clinical and lifestyle information:

1. **Logistic Regression** – Interpretable baseline model
2. **Random Forest** – Ensemble method for non-linear patterns
3. **Gradient Boosting** – State-of-the-art ensemble technique

The analysis explores two different data preprocessing strategies for handling missing values in the "Alcohol Intake" column to evaluate their impact on model performance.

**Author:** Paulina Hinc  
**Date:** 25/01/2026  
**Course:** Statistical and Analytical Methods of Big Data

## 📊 Dataset Description

### Source
The dataset was obtained from [OpenDataBay Healthcare Dataset](https://www.opendatabay.com/data/healthcare/a0f6311e-e20a-4689-af6b-ef402e710454) (dataset unavailable as of 14/12/2025).

### Dataset Characteristics
- **Total Observations:** 1,000 patients
- **Features:** 15 predictor variables + 1 target variable
- **Target Variable:** Heart Disease (binary: 0 = No, 1 = Yes)
- **Class Distribution:** 60.8% No disease, 39.2% Disease present (slightly imbalanced)

### Features

#### Numerical Variables (7):
| Variable | Description | Notes |
|----------|-------------|-------|
| Age | Patient age in years | Range: ~37-86 years |
| Cholesterol | Cholesterol level (mg/dL) | ~200 unique values |
| Blood Pressure | Systolic blood pressure (mmHg) | ~90 unique values |
| Heart Rate | Resting heart rate (bpm) | ~40 unique values |
| Exercise Hours | Weekly exercise hours | 0-9 hours |
| Stress Level | Self-reported stress (0-9 scale) | 10 unique values |
| Blood Sugar | Fasting blood sugar (mg/dL) | ~130 unique values |

#### Categorical Variables (8):
| Variable | Categories | Notes |
|----------|-----------|-------|
| Gender | Female, Male | - |
| Smoking | Current, Never, Former | - |
| Alcohol Intake | Heavy, Moderate, None | ⚠️ 34% missing values |
| Family History | Yes, No | - |
| Diabetes | Yes, No | - |
| Obesity | Yes, No | - |
| Exercise Induced Angina | Yes, No | - |
| Chest Pain Type | Typical Angina, Atypical Angina, Non-anginal Pain, Asymptomatic | - |

### Data Quality
- **No outliers detected** – All numerical features show even distributions
- **No multicollinearity** – VIF analysis confirms predictor independence
- **Missing values** – Only in "Alcohol Intake" column (340 out of 1,000 records)
- **Weak correlations** – Predictors are weakly correlated with each other (max |r| = 0.09)

## 📁 Project Structure

```
Heart_Disease_Prediction/
├── notebooks/
│   └── Heart_Disease_Paulina_Hinc_enhanced_min.ipynb  # Main analysis
├── data/
│   └── heart_disease_dataset.csv                       # Input dataset
├── README.md                                           # This file
└── requirements.txt                                    # Python dependencies
```

## 🔧 Installation

### Requirements
- Python 3.10+
- pip package manager

### Setup

```bash
# Clone or download the project
cd Heart_Disease_Prediction

# Install required packages
pip install -r requirements.txt
```

### Dependencies
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
statsmodels>=0.13.0
jupyter>=1.0.0
```

## 💻 Usage

### Running the Analysis

```bash
# Open Jupyter notebook
jupyter notebook notebooks/Heart_Disease_Paulina_Hinc_enhanced_min.ipynb
```

### Project Workflow

The notebook follows this structure:

1. **Exploratory Data Analysis (EDA)**
   - Data shape and types inspection
   - Missing value analysis
   - Distribution analysis (histograms, boxplots)
   - Correlation analysis
   - Multicollinearity check (VIF)

2. **Data Preprocessing** – Two variants:
   - **Variant 1 (MODE):** Missing values imputed using mode
   - **Variant 2 (NO ALCOHOL INTAKE):** Missing values replaced with "No alcohol intake"

3. **Model Training & Evaluation**
   - Hyperparameter tuning via GridSearchCV
   - Cross-validation assessment
   - Test set evaluation with multiple metrics

4. **Results Comparison**
   - ROC curves visualization
   - Metric comparison table (Accuracy, Precision, Recall, F1)
   - Feature importance analysis

## 🔬 Methodology

### Data Preprocessing Pipeline

```python
# Numeric Features
→ IQR-based outlier capping
→ StandardScaler normalization

# Categorical Features
→ Handling missing values (two strategies)
→ One-Hot Encoding
```

### Custom Transformer

**OutlierCapperIQR:** Custom scikit-learn transformer that uses Interquartile Range (IQR) method to cap outliers:
- Lower bound: Q1 - 1.5 × IQR
- Upper bound: Q3 + 1.5 × IQR

### Train-Test Split
- **Training set:** 75% (750 samples)
- **Test set:** 25% (250 samples)
- **Stratification:** Applied to maintain class distribution
- **Random state:** 42 (reproducibility)

### Cross-Validation
- **Method:** Stratified K-Fold (k=5)
- **Purpose:** Assess model stability and prevent overfitting

### Hyperparameter Tuning
- **Method:** GridSearchCV
- **Scoring metric:** ROC AUC
- **Cross-validation:** 5-fold Stratified

## 📈 Results

### Model Performance Comparison (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression (MODE)** | 0.876 | 0.853 | 0.862 | 0.857 | 0.932 |
| Logistic Regression (NO ALCOHOL) | 0.872 | 0.844 | 0.862 | 0.853 | 0.927 |
| **Random Forest (MODE)** | 0.956 | 0.949 | 0.949 | 0.949 | 0.995 |
| Random Forest (NO ALCOHOL) | 0.956 | 0.949 | 0.949 | 0.949 | 0.995 |
| **Gradient Boosting (MODE)** | 0.964 | 0.960 | 0.960 | 0.960 | 0.998 |
| Gradient Boosting (NO ALCOHOL) | 0.964 | 0.960 | 0.960 | 0.960 | 0.998 |

### Top Predictive Features (Logistic Regression)

1. **Age** (coefficient: +0.156) – Strongest predictor; older patients at higher risk
2. **Cholesterol** (coefficient: +0.142) – Higher cholesterol increases risk
3. **Chest Pain Type: Typical Angina** – Strong indicator of disease presence
4. **Exercise Induced Angina: Yes** – Significant risk factor
5. **Blood Pressure** – Moderate positive correlation with disease risk

### Key Performance Metrics

- **Best overall model:** Gradient Boosting (MODE variant)
  - ROC AUC: 0.998
  - F1-Score: 0.960
  - Accuracy: 0.964

- **Model stability:** All models perform consistently between training and test sets, indicating no overfitting

- **Cross-validation (LR MODE):** Average ROC AUC: 0.951 ± 0.019 – Stable across folds

## 🔍 Key Findings

### 1. Data Preprocessing Strategy Impact
✅ **Finding:** MODE and NO ALCOHOL INTAKE variants produce nearly identical results
- Both strategies yield the same top predictive features
- ROC AUC and F1-scores are virtually identical
- **Conclusion:** The choice of alcohol imputation method has minimal impact on model performance

### 2. Feature Importance
✅ **Strong predictors:**
- Age (strongest correlation with target)
- Cholesterol
- Chest Pain Type
- Exercise Induced Angina

✅ **Weak predictors:**
- Smoking status (surprisingly, has limited predictive power)
- Alcohol intake (limited discriminative ability)

### 3. Model Comparison
✅ **Ensemble methods significantly outperform baseline:**
- Logistic Regression: ROC AUC = 0.932
- Random Forest: ROC AUC = 0.995
- Gradient Boosting: ROC AUC = 0.998

✅ **Reason:** Non-linear relationships and complex patterns captured better by tree-based models

### 4. No Multicollinearity
✅ All VIF values < 2.0, confirming predictor independence

### 5. No Outliers Detected
✅ Numerical features have symmetric distributions without extreme values

## 📊 Visualizations Included

- **Histogram distributions** – All numerical features
- **Boxplots** – Outlier detection
- **Correlation heatmap** – Feature relationships
- **Pairplot** – Multi-dimensional relationships colored by target
- **ROC curves** – Model discrimination comparison
- **Feature importance charts** – Top predictive variables
- **Threshold optimization curve** – F1 vs decision threshold

## 🎓 Conclusions

1. **Dataset quality:** The heart disease dataset contains highly informative features that enable excellent predictive performance
2. **Preprocessing robustness:** The pipeline prevents data leakage and handles missing values effectively
3. **Model selection:** Gradient Boosting is recommended as the best performing model (ROC AUC: 0.998, F1: 0.960)
4. **Clinical relevance:** Age, cholesterol, and chest pain type are the strongest clinical indicators
5. **Practical application:** The models can reliably support clinical decision-making as supplementary tools

## 🚀 Future Improvements

- [ ] **Test on external datasets** – Validate generalization to different populations
- [ ] **Explainability analysis** – Use SHAP values for model interpretability
- [ ] **Additional algorithms** – Test XGBoost, LightGBM, or neural networks
- [ ] **Threshold optimization** – Select decision threshold based on clinical requirements (minimize false negatives vs false positives)
- [ ] **Class imbalance handling** – Explore SMOTE or class weights in detail
- [ ] **Feature engineering** – Create polynomial features or interactions
- [ ] **Cross-validation on ensemble predictions** – Use stacking to combine models
- [ ] **Deployment** – Package model as REST API or web app

## 📚 References

- scikit-learn documentation: https://scikit-learn.org/
- Gradient Boosting theory: https://scikit-learn.org/stable/modules/ensemble.html#hist-gradient-boosting
- ROC AUC interpretation: https://scikit-learn.org/stable/modules/model_evaluation.html#roc-metrics

## 📄 License

This project is provided as-is for educational purposes.

---

**Questions or Feedback?**  
For issues, suggestions, or collaborations, feel free to reach out.

**Repository:** Heart Disease Prediction Model  
**Last Updated:** 25/01/2026
