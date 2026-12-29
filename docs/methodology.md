# Methodology

## Workflow

1. Data preparation and train-test validation.
2. Data cleaning and feature engineering.
3. IQR-based outlier identification and capping.
4. Numeric and categorical preprocessing.
5. Random oversampling inside the training pipeline.
6. Decision Tree, Random Forest, and Voting Classifier.
7. Stratified 5-fold cross-validation.
8. RandomizedSearchCV hyperparameter optimization.
9. Evaluation using the held-out testing dataset.
10. Permutation feature importance.

## Leakage Prevention

Preprocessing and oversampling are encapsulated in the
training pipeline. The testing dataset is not used to fit
these components.

Random oversampling is applied only during model fitting.

## Important Note

The final selected deployment candidate is the tuned
Voting Classifier. The direct Random Forest experiment
achieved a higher F1-score and is reported transparently
as part of the model comparison.
