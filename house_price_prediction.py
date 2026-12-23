# ==========================================================
# House Price Prediction using Linear Regression
# Author: Anshu Chourasia
# Description:
# Predict house prices using a Linear Regression model.
# ==========================================================

# =========================
# Import Required Libraries
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Step 1: Load the Dataset
# =========================
df = pd.read_csv("house-price-prediction/Housing.csv")

# =========================
# Step 2: Explore the Dataset
# =========================
print("\nFirst 5 Rows")
print(df.head())

print("\nLast 5 Rows")
print(df.tail())

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nDataset Shape")
print(df.shape)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nTotal Rows")
print(df.shape[0])

print("\nTotal Columns")
print(df.columns.value_counts().sum())

print("\nColumn Names")
print(df.columns.tolist())

print("\nTarget Variable (Price)")
print(df["price"])

print("\nFirst Five Columns")
print(df.iloc[:, :5])

# ====================================
# Step 3: Identify Numerical & Categorical Columns
# ====================================
numerical_columns = df.select_dtypes(include="number").columns
categorical_columns = df.select_dtypes(include="object").columns

print(f"\nNumber of Numerical Columns : {numerical_columns.size}")
print(f"Number of Categorical Columns : {categorical_columns.size}")

# ====================================
# Step 4: Find Binary (Yes/No) Columns
# ====================================
for col in categorical_columns:
    unique_values = set(df[col].unique())

    if unique_values == {"yes", "no"}:
        print(f"{col} is a Yes/No column")

print("\nUnique values in furnishingstatus")
print(df["furnishingstatus"].unique())

# ====================================
# Step 5: Convert Yes/No into 1/0
# ====================================
yes_no_columns = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

for col in yes_no_columns:
    df[col] = df[col].map({"yes": 1, "no": 0})

print("\nBinary Encoded Columns")
print(df[yes_no_columns].head())

# ====================================
# Step 6: One-Hot Encoding
# ====================================
df = pd.get_dummies(
    df,
    columns=["furnishingstatus"],
    drop_first=True
)

print("\nColumns After Encoding")
print(df.columns)

# ====================================
# Step 7: Separate Features and Target
# ====================================
X = df.drop("price", axis=1)
y = df["price"]

print("\nFeature Matrix Shape")
print(X.shape)

print("\nTarget Shape")
print(y.shape)

print("\nFeatures")
print(X.head())

print("\nTarget")
print(y.head())

# ====================================
# Step 8: Train-Test Split
# ====================================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Feature Shape :", X_train.shape)
print("Testing Feature Shape  :", X_test.shape)
print("Training Target Shape  :", y_train.shape)
print("Testing Target Shape   :", y_test.shape)

# ====================================
# Step 9: Train Linear Regression Model
# ====================================
from sklearn.linear_model import LinearRegression

model = LinearRegression()

# Learn the relationship between features and target
model.fit(X_train, y_train)

# ====================================
# Step 10: Make Predictions
# ====================================
y_pred = model.predict(X_test)

print("\nFirst 10 Predictions")
print(y_pred[:10])

# ====================================
# Step 11: Evaluate the Model
# ====================================
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)      # Don't overwrite the function name

print("\n========== Model Performance ==========")
print(f"MAE      : {mae:.2f}")
print(f"MSE      : {mse:.2f}")
print(f"RMSE     : {rmse:.2f}")
print(f"R² Score : {r2:.4f}")

# ====================================
# Step 12: Visualization
# ====================================
plt.figure(figsize=(8, 6))

# Scatter plot of Actual vs Predicted prices
plt.scatter(
    y_test,
    y_pred,
    alpha=0.7,
    color="royalblue"
)

# Ideal prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--",
    linewidth=2,
    label="Perfect Prediction"
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")
plt.legend()

plt.show()