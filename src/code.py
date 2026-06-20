import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


df = pd.read_csv('Data/raw/trainset.csv')

x = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
y = df['Loan_Status']

y = y.map({'Y': 1, 'N': 0})
x['Dependents'] = x['Dependents'].map({'0': 0, '1': 1, '2': 2, '3+': 3})

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

numerical_feature_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_feature_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder())
])


cat_features = [ "Gender",
    "Married",
    "Property_Area",
    "Self_Employed",
    "Education"]



num_features = ['Dependents', "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_feature_pipeline, num_features),
        ('cat', categorical_feature_pipeline, cat_features)
    ]
)


model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
    ])

model.fit(x_train, y_train)
y_pred = model.predict(x_test)


print('Accuracy:', accuracy_score(y_test, y_pred))
print('Classification Report:\n', classification_report(y_test, y_pred))
print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))  

joblib.dump(model, 'loan_approval_prediction.joblib')

