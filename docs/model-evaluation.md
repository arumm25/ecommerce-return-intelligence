# Model Evaluation

## Final Deployment Candidate

Voting Classifier - Hyperparameter Tuning

| Metric | Score |
|---|---:|
| Accuracy | 0.8058 |
| Precision | 0.5928 |
| Recall | 0.7128 |
| F1-Score | 0.6473 |

## Base Learners

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree

## Evaluation Protocol

- Testing records: 5,000
- Training records: 20,000
- Cross-validation: Stratified 5-Fold
- Optimization metric: F1-score

## Comparison

The direct Random Forest achieved F1-score 0.8782.
The tuned Voting Classifier achieved F1-score 0.6473.

The selected deployment model prioritizes the tuned,
preprocessed model scenario and its recall trade-off.

These results should not be interpreted as proof that
the selected model is universally superior.
