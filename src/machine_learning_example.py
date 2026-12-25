# Machine learning: predict a salary by learning the rule from historical data.
#
# Compare with rule_based_ai.py, where the programmer wrote every rule by hand.
# Here we only provide examples (experience -> salary) and the model works out
# the rule itself: salary = 10,000 * experience + 30,000.

# Import Pandas for the data table and the LinearRegression model
import pandas as pd

from sklearn.linear_model import LinearRegression

# Step 1: Create historical employee data
# Six past employees. Each key is a column name, each list fills that column,
# so row 0 is 1 year -> $40,000 and row 5 is 6 years -> $90,000.
df = pd.DataFrame(
    {
        "experience": [1, 2, 3, 4, 5, 6],
        "salary": [40000, 50000, 60000, 70000, 80000, 90000],
    }
)

# Step 2: Select input features
# Double brackets -> DataFrame (2D table), shape (6, 1).
X = df[["experience"]]

# Step 3: Select target
# Single brackets -> Series (1D), shape (6,).
y = df["salary"]

# Step 4: Create ML model
# An untrained model: it doesn't know any rule yet.
model = LinearRegression()

# Step 5: Train the model
# fit() finds the straight line that best matches the six examples.
# This is the "learning" step — no rule was written by hand.
model.fit(X, y)

# Step 6: Create new employee data
# Same column name as X, so the model can match features by name.
new_employee = pd.DataFrame({"experience": [7]})

# Step 7: Predict salary
# Applies the learned rule: 10,000 * 7 + 30,000 = 100,000 -> array([100000.])
prediction = model.predict(new_employee)

# Step 8: Display results
# ",.2f" adds thousands separators and rounds to 2 decimal places.
# Output: Predicted salary: $100,000.00
print(f"Predicted salary: ${prediction[0]:,.2f}")

# The learned slope: salary rises $10,000 per extra year.
# coef_ is an array with one value per feature.
# Output: Coefficient: [10000.]
print("Coefficient:", model.coef_)

# The learned starting salary at 0 years. Printed raw, it shows a tiny
# floating-point rounding error instead of exactly 30000; format it with
# f"{model.intercept_:,.2f}" to display $30,000.00.
# Output: Intercept: 29999.999999999993
print("Intercept:", model.intercept_)
