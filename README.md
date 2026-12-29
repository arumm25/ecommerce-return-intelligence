<div align="center">

![Return Intelligence](assets/project-banner.svg)

</div>

<div align="center">

# RETURN INTELLIGENCE

### Predicting Returns. Empowering Better Decisions.

**An End-to-End Machine Learning Project for E-Commerce Return Prediction**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Deployment_Ready-2EA44F)](#deployment)

[Overview](#overview) ·
[Methodology](#methodology) ·
[Performance](#model-performance) ·
[Installation](#installation) ·
[Deployment](#deployment)

</div>

---

## Overview

**Return Intelligence** is a machine learning application designed
to predict whether an e-commerce order is likely to be returned.

The project explores how customer characteristics, product
attributes, order information, and shipping conditions can be
used to identify potential product returns.

The system combines supervised machine learning, data
preprocessing, class imbalance handling, hyperparameter
optimization, and an interactive Streamlit dashboard.

### Project Highlights

- End-to-end machine learning workflow.
- 25,000 records divided into training and testing datasets.
- Three classification algorithms.
- Nine model-scenario combinations evaluated.
- Random oversampling applied to training data.
- Stratified 5-fold cross-validation.
- Hyperparameter optimization using RandomizedSearchCV.
- Permutation feature importance.
- Interactive prediction dashboard.
- Individual and batch prediction capabilities.

---

## Problem Statement

Product returns create operational costs and uncertainty
for e-commerce businesses.

Identifying orders with a higher likelihood of being returned
can support better operational planning, customer service,
and return-management strategies.

This project investigates the application of machine learning
for binary return classification.

**Target variable**

| Value | Meaning |
|---|---|
| 0 | No Return |
| 1 | Return Requested |

---

## Dataset Overview

| Component | Description |
|---|---:|
| Total records | 25,000 |
| Training records | 20,000 |
| Testing records | 5,000 |
| Input features | 17 |
| Target classes | 2 |
| Training class distribution | 15,000 / 5,000 |
| Training distribution after oversampling | 15,000 / 15,000 |

The dataset was divided into training and testing sets.
The testing dataset was not used to fit the preprocessing
or oversampling components.

*Note: Dataset provenance and licensing should be documented
separately according to the original dataset source.*

---

## Methodology

The project follows a structured machine learning workflow.

### 1. Data Preparation

- Training and testing separation.
- Feature selection.
- Schema validation.
- Target alignment.
- Duplicate record inspection.

### 2. Data Cleaning

- Placeholder normalization.
- Categorical value normalization.
- Numeric conversion.
- Account age normalization.
- Date feature engineering.
- Missing-value inspection.

### 3. Outlier Handling

The Interquartile Range (IQR) method was used to identify
outliers.

IQR capping was applied to:

- Product weight.
- Order amount hike percentage.
- Locker distance.

### 4. Preprocessing

| Component | Technique |
|---|---|
| Missing numeric values | SimpleImputer |
| Missing categorical values | SimpleImputer |
| Numerical scaling | StandardScaler |
| Categorical encoding | OneHotEncoder |
| Outlier handling | IQR Capping |

### 5. Class Imbalance Handling

RandomOverSampler was applied to the training pipeline.

The training class distribution changed from:

| Class | Before | After |
|---|---:|---:|
| No Return | 15,000 | 15,000 |
| Return | 5,000 | 15,000 |

The testing dataset remained unchanged.

### 6. Model Development

Three classification models were investigated:

- Decision Tree.
- Random Forest.
- Voting Classifier.

### 7. Hyperparameter Optimization

RandomizedSearchCV was used with stratified 5-fold
cross-validation.

The optimization objective was the F1-score.

---


## Machine Learning Workflow

![Machine Learning Workflow](assets/ml-workflow.svg)

## Model Performance Visualization

![Model Performance](assets/model-performance.png)

## Model Performance

Nine model-scenario combinations were evaluated.

### Complete Experiment Results

| Model | Scenario | Accuracy | Precision | Recall | F1-Score |
|---|---|---:|---:|---:|---:|
| Decision Tree | Direct | 0.8018 | 0.5778 | 0.7696 | 0.6600 |
| Decision Tree | Preprocessing | 0.7944 | 0.5867 | 0.6008 | 0.5937 |
| Decision Tree | Tuned | 0.7680 | 0.5322 | 0.5944 | 0.5616 |
| Random Forest | Direct | 0.9424 | 0.9318 | 0.8304 | 0.8782 |
| Random Forest | Preprocessing | 0.8432 | 0.9131 | 0.4120 | 0.5678 |
| Random Forest | Tuned | 0.8108 | 0.6116 | 0.6664 | 0.6378 |
| Voting Classifier | Direct | 0.8604 | 0.8823 | 0.5096 | 0.6460 |
| Voting Classifier | Preprocessing | 0.7790 | 0.5498 | 0.6408 | 0.5918 |
| Voting Classifier | Tuned | 0.8058 | 0.5928 | 0.7128 | 0.6473 |

### Selected Deployment Model

The selected deployment model is the **Voting Classifier
with Hyperparameter Tuning**.

| Metric | Result |
|---|---:|
| Accuracy | 80.58% |
| Precision | 59.28% |
| Recall | 71.28% |
| F1-Score | 64.73% |

The model uses soft voting with three base learners:

1. Logistic Regression.
2. K-Nearest Neighbors.
3. Decision Tree.

The selection prioritizes the tuned and preprocessed
deployment candidates. It is important to note that
the direct Random Forest experiment achieved a higher
F1-score of 0.8782 and remains the strongest result
in the overall experiment comparison.

The selected Voting Classifier provides a different
precision-recall trade-off, with higher recall than
the tuned Random Forest.

---

## Feature Importance

Permutation feature importance was used to examine
the contribution of input features to model performance.

### Top 10 Features

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | order_amount_hike_pct | 0.22849 |
| 2 | origin_zone_code | 0.11192 |
| 3 | promised_delivery_days | 0.07235 |
| 4 | order_date | 0.05853 |
| 5 | product_category | 0.05818 |
| 6 | customer_city | 0.05653 |
| 7 | account_age_months | 0.05422 |
| 8 | estimated_monthly_spend_usd | 0.05386 |
| 9 | order_priority | 0.05079 |
| 10 | shipping_method | 0.04873 |

Importance values represent the mean decrease in
F1-score under permutation, based on the experiment.

They indicate predictive contribution, not causation.

---

## Application Features

The Streamlit application is organized into five main sections.

| Section | Function |
|---|---|
| Dashboard Overview | Project overview and model information |
| Return Prediction | Individual order prediction |
| Batch Prediction | Multiple predictions from CSV |
| Model Performance | Model evaluation metrics |
| About Model | Methodology and model information |

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| Imbalanced-learn | Class imbalance handling |
| Plotly | Interactive visualization |
| Streamlit | Web application |
| Google Colab | Experiment environment |
| GitHub | Version control and portfolio |
| Streamlit Community Cloud | Application hosting |

---

## Repository Structure

```text
ecommerce-return-intelligence/
│
├── app.py
├── custom_transformers.py
├── requirements.txt
├── .python-version
├── .gitignore
│
├── Model/
│   └── best_return_prediction_model.pkl
│
├── assets/
│   ├── dashboard-preview.png
│   └── feature-importance.png
│
└── docs/
    ├── iqr_capping_metadata.json
    ├── streamlit_diagnostic.json
    ├── compatibility_report.json
    ├── project_info.json
    ├── methodology.md
    ├── model-evaluation.md
    └── model-documentation.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/arumm25/ecommerce-return-intelligence.git

cd ecommerce-return-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## Deployment

The application is prepared for deployment through
Streamlit Community Cloud.

Deployment steps:

1. Upload the project files to GitHub.
2. Open Streamlit Community Cloud.
3. Connect the GitHub repository.
4. Select `app.py` as the main application file.
5. Deploy the application.

---

## Limitations

- The model is trained on the available experimental dataset.
- Performance may differ on new operational data.
- Predictions represent model estimates, not guaranteed outcomes.
- Feature importance does not establish causal relationships.
- Further external validation and monitoring are required
  before production business use.

The direct Random Forest experiment also indicates that
model selection should be revisited if the deployment
objective or preprocessing requirements change.

---

## Future Improvements

- Evaluate additional ensemble algorithms.
- Perform probability calibration.
- Optimize the classification threshold.
- Conduct external validation.
- Add model monitoring and drift detection.
- Improve dashboard analytics.
- Integrate with an e-commerce order management system.

---

## Author

**Arumm25**

Machine Learning & Data Analytics Portfolio Project.

GitHub: [@arumm25](https://github.com/arumm25)

---

<div align="center">

**RETURN INTELLIGENCE**

*Predicting Returns. Empowering Better Decisions.*

</div>
