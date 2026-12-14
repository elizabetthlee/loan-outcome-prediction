# Loan Outcome Prediction

## Overview

This project uses machine learning to predict whether a borrower will fully repay a loan or have it charged off. Using over 1.34 million LendingClub loan records, I developed and evaluated classification models to identify credit risk and analyze the tradeoff between detecting high-risk loans and incorrectly flagging reliable borrowers.

[View Project Notebook](loan_outcome_prediction.ipynb)

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- SHAP
- Google Colab

## Dataset

The project uses historical LendingClub loan data from 2007 through 2018.

- Total loans after preprocessing: 1,344,079
- Fully paid loans: 80.04%
- Charged-off loans: 19.96%
- Training and testing split: 80/20

## Feature Selection

Eight features were selected to capture borrower creditworthiness, financial stability, and loan characteristics.

- FICO score range
- Debt-to-income ratio
- Revolving credit utilization
- Annual income
- Loan amount
- Delinquencies within the past two years
- Credit inquiries within the past six months
- Loan term

The target variable is `loan_status`, classified as either Fully Paid or Charged Off.

## Methodology

- Cleaned and processed large-scale loan data using batch loading.
- Built preprocessing pipelines for numerical scaling and categorical encoding.
- Addressed class imbalance using weighted classification models.
- Trained and compared Logistic Regression, Random Forest, and XGBoost.
- Performed hyperparameter tuning using Grid Search and Successive Halving with cross-validation.
- Evaluated model performance using ROC-AUC, precision, recall, F1-score, and confusion matrices.
- Applied SHAP to interpret feature importance and individual predictions.

## Model Performance

The following results were obtained on a held-out test set of 268,816 loans using a classification threshold of 0.50.

| Model | ROC-AUC | Precision | Recall | F1-Score |
|-------|---------|-----------|--------|----------|
| Logistic Regression | 0.6777 | 30.04% | 60.22% | 0.4009 |
| Random Forest | 0.6830 | 32.71% | 51.23% | 0.3993 |
| XGBoost | 0.6891 | 30.17% | 63.86% | 0.4098 |
| Tuned XGBoost | 0.6895 | 30.16% | 63.94% | 0.4099 |

Precision, recall, and F1-score refer to the charged-off class.

Tuned XGBoost achieved the highest ROC-AUC, with a marginal improvement over the baseline XGBoost model.

## Threshold Analysis

I evaluated different classification thresholds to understand how decision boundaries affect credit risk detection.

| Threshold | Precision | Recall | Missed Charge-Offs |
|-----------|-----------|--------|---------------------|
| 0.50 | 30.16% | 63.94% | 19,349 |
| 0.40 | 25.60% | 83.54% | 8,834 |

Lowering the classification threshold from 0.50 to 0.40 identified 10,515 additional charged-off loans while generating 50,829 additional false positives.

This demonstrates the tradeoff between minimizing potential credit losses and incorrectly identifying borrowers as high-risk.

## Key Findings

- Tuned XGBoost achieved the highest ROC-AUC of 0.6895.
- Random Forest achieved the highest precision at 32.71%.
- Lowering the classification threshold increased charge-off recall from 63.94% to 83.54%.
- SHAP analysis identified loan term, FICO score, and annual income as influential features in the baseline XGBoost model.
- Hyperparameter tuning produced only a marginal improvement, suggesting that additional feature engineering may offer greater opportunities for improvement.

## Future Improvements

- Incorporate additional borrower and credit history features.
- Evaluate model performance on loans issued in later years.
- Explore cost-sensitive classification to account for financial losses.
- Develop an interactive credit risk dashboard.

## Data Source

LendingClub historical loan dataset (2007–2018).

The dataset is not included in this repository due to its size. To reproduce the analysis, update the dataset path in the notebook and run the cells in order.
