# Model Documentation

## Model

Voting Classifier with soft voting.

## Base Estimators

1. Logistic Regression
2. K-Nearest Neighbors
3. Decision Tree

## Selected Hyperparameters

| Parameter | Value |
|---|---|
| voting | soft |
| weights | None |
| logistic regression C | 10 |
| KNN neighbors | 11 |
| KNN weights | distance |
| Decision Tree max depth | 10 |
| Decision Tree min samples leaf | 10 |

## Target Mapping

| Class | Meaning |
|---|---|
| 0 | Tidak Retur |
| 1 | Retur |

## Input Schema

The model expects 17 original input features.
Date engineering and preprocessing are performed
inside the serialized pipeline.

## Prediction Output

The model provides:

- Predicted class.
- Class probability.

## Important

The serialized model and custom transformer must be
loaded using compatible Python and library versions.
