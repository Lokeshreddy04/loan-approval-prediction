# Loan Approval Prediction

## Overview

This project predicts whether a loan application will be approved using machine learning classification techniques.

The goal is to automate loan eligibility assessment based on applicant information such as income, education, marital status, credit history, and loan details.

---

## Dataset

### Features

* Gender
* Married
* Dependents
* Education
* Self_Employed
* ApplicantIncome
* CoapplicantIncome
* LoanAmount
* Loan_Amount_Term
* Credit_History
* Property_Area

### Target

* Loan_Status

  * Y = Approved
  * N = Rejected

---

## Data Preprocessing

### Missing Values

Numerical Features:

* Median Imputation

Categorical Features:

* Most Frequent Imputation

### Feature Engineering

* OneHotEncoder for categorical variables
* StandardScaler for numerical variables
* ColumnTransformer
* Pipeline

---

## Model

Logistic Regression

---

## Evaluation Results

| Metric   | Value  |
| -------- | ------ |
| Accuracy | 78.86% |

### Classification Report

Class 0 (Rejected):

* Precision: 0.95
* Recall: 0.42

Class 1 (Approved):

* Precision: 0.76
* Recall: 0.99

---

## Machine Learning Concepts Demonstrated

* Classification
* Logistic Regression
* Missing Value Handling
* One Hot Encoding
* Feature Scaling
* Pipelines
* ColumnTransformer
* Confusion Matrix
* Classification Report

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Joblib

---

## Project Structure

loan-approval-prediction/

├── data/

├── src/

├── models/

├── README.md

├── requirements.txt

└── .gitignore

---

## Future Improvements

* Decision Trees
* Random Forest
* Cross Validation
* Hyperparameter Tuning
* XGBoost
