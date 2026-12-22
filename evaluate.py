"""Reproduce the decision tree results in the README."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("dataset/Raw_dataset.csv", sep="\t")

# Zero is not a possible value for these measurements
for col in ["RestingBP", "Cholesterol"]:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# Cap outliers with the IQR method
for col in ["RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]:
    q1, q3 = df[col].quantile([0.25, 0.75])
    margin = 1.5 * (q3 - q1)
    df[col] = df[col].clip(q1 - margin, q3 + margin)

# Group age and ST depression, then encode every category
df["Age"] = pd.cut(df["Age"], [0, 40, 60, 120])
df["Oldpeak"] = pd.cut(df["Oldpeak"], [-10, 0.05, 1.5, 3, 10])
categories = ["Sex", "ChestPainType", "RestingECG", "ST_Slope",
              "ExerciseAngina", "Age", "Oldpeak"]
names = {"Age": ["Young", "Middle", "Old"],
         "Oldpeak": ["Normal", "Mild", "Moderate", "Old"]}
for col in categories:
    if col in names:
        df[col] = df[col].cat.rename_categories(names[col])
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

numeric = ["RestingBP", "Cholesterol", "MaxHR"]
df[numeric] = StandardScaler().fit_transform(df[numeric])

X = df.drop(columns="HeartDisease")
y = df["HeartDisease"]

for test_size in (0.2, 0.3, 0.4):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=1)
    for criterion in ("entropy", "gini"):
        model = DecisionTreeClassifier(criterion=criterion, random_state=1)
        pred = model.fit(X_train, y_train).predict(X_test)
        print(f"test={test_size:.0%} {criterion:8}"
              f" accuracy={accuracy_score(y_test, pred):.1%}"
              f" recall={recall_score(y_test, pred):.1%}"
              f" precision={precision_score(y_test, pred):.1%}")
