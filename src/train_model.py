# train_model.py
"""
Train a simple Linear Regression model to predict student exam scores.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 1: Load the dataset
data = pd.read_csv("data/student_scores.csv")

# Step 2: Explore the data
print("Dataset Head:\n", data.head())
print("\nDataset Info:\n")
data.info()
print("\nBasic Statistics:\n", data.describe())

# Step 3: Split into features and labels
X = data[['Hours']]
y = data['Score']

# Step 4: Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance:\nMean Absolute Error: {mae:.2f}\nR² Score: {r2:.2f}")

# Step 8: Visualize regression line
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.title('Study Hours vs Exam Score')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.legend()
plt.savefig("results/model_results.png")
plt.show()
