import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("car data.csv")

# First 5 rows
print("First 5 Rows:")
print(data.head())

# Dataset info
print("\nDataset Info:")
print(data.info())

# Missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Convert categorical columns
data = pd.get_dummies(
    data,
    columns=['Fuel_Type', 'Selling_type', 'Transmission'],
    drop_first=True
)

# Features and target
X = data.drop(['Car_Name', 'Selling_Price'], axis=1)
Y = data['Selling_Price']

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2
)

# Train model
model = LinearRegression()
model.fit(X_train, Y_train)

# Prediction
prediction = model.predict(X_test)

# Accuracy
print("\nMean Absolute Error:", mean_absolute_error(Y_test, prediction))
print("R2 Score:", r2_score(Y_test, prediction))

# Graph
plt.figure(figsize=(8,6))
plt.scatter(Y_test, prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()