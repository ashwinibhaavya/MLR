# Multiple Linear Regression

import numpy as np
from sklearn.linear_model import LinearRegression

# Features: Size, Bedrooms, Age
X = np.array([
    [1000, 2, 5],
    [1500, 3, 2],
    [2000, 4, 1],
    [1200, 2, 4]
])

# Target: Price
y = np.array([200000, 300000, 400000, 250000])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict new house
new_house = np.array([[1600, 3, 3]])
predicted_price = model.predict(new_house)

print("Predicted Price:", predicted_price[0])
