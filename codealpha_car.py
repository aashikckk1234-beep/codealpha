# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("car_data.csv")  # change file name if needed

# Show first rows
print(df.head())

# Data preprocessing
# Drop missing values
df = df.dropna()

# Convert categorical columns to numeric
df = pd.get_dummies(df, drop_first=True)

# Define features (X) and target (y)
X = df.drop("price", axis=1)   # target column should be 'price'
y = df["price"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Sample prediction
sample = X_test.iloc[0:1]
predicted_price = model.predict(sample)
print("Predicted Price:", predicted_price)
