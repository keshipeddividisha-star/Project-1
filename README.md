# Project-1
Credit Scoring Model to predict loan defaulters using Logistic Regression, Decision Tree and Random Forest — CodeAlpha ML Internship Task 1
# Credit Scoring Model — CodeAlpha ML Internship Task 1

## Overview
An end-to-end Credit Scoring System that predicts an individual's 
creditworthiness using past financial data. Built as part of the 
Machine Learning Internship at CodeAlpha.

## Objective
Predict whether a loan applicant will default based on 
their financial history.

## Tech Stack
- Python 3.11
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn

## Features
- 10,000 applicant dataset with 19 financial features
- Feature engineering — DTI ratio, credit utilization, 
  payment history, income volatility index
- 3 classification models — Logistic Regression, 
  Decision Tree, Random Forest
- Class imbalance handling using class_weight=balanced
- Evaluation metrics — Precision, Recall, F1-Score, AUC-ROC
- 9-panel visualization dashboard
- Live applicant risk predictor

## Model Results
| Model               | Accuracy | F1-Score | AUC-ROC |
|---------------------|----------|----------|---------|
| Logistic Regression | 83.2%    | 77.0%    | 0.865   |
| Decision Tree       | 80.5%    | 72.7%    | 0.821   |
| Random Forest       | 91.8%    | 85.2%    | 0.924   |

## Best Model
Random Forest — Accuracy: 91.8% | AUC-ROC: 0.924

## How to Run

1. Clone the repository
git clone https://github.com/yourusername/CodeAlpha-Task1-Credit-Scoring-Model.git

2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn

3. Run the model
python credit_scoring_model.py

## Output
- credit_scoring_results.png — 9-panel visualization dashboard
- Terminal output with full evaluation report

## Internship
CodeAlpha Machine Learning Internship
