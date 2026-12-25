# Predict an employee's salary from years of experience, this time using a
# Pandas DataFrame instead of plain Python lists.
#
# In real projects data comes from CSV files, databases or APIs, and Pandas
# is the usual way to load and handle it before passing it to scikit-learn.

# Import Pandas (aliased as pd by convention) and the LinearRegression model
import pandas as pd
from sklearn.linear_model import LinearRegression

# Create employee dataset
# A DataFrame is a table: each dictionary key becomes a column name and each
# list becomes that column's values. Row 0 is 1 year -> $40,000, and so on.
df = pd.DataFrame({
    "experience": [1, 2, 3, 4, 5],
    "salary": [40000, 50000, 60000, 70000, 80000]
})

# Select input features
# Double brackets pass a list of column names, so the result is a DataFrame
# (2D table) with shape (5, 1) — the same shape as [[1], [2], [3], [4], [5]].
X = df[["experience"]]

# Select target
# Single brackets select one column as a Series (1D) with shape (5,) —
# the same shape as [40000, 50000, 60000, 70000, 80000].
y = df["salary"]

# Create and train model
# fit() works exactly as with lists. It also remembers the column names
# from X in model.feature_names_in_, here array(['experience']).
model = LinearRegression()
model.fit(X, y)

# Create new employee data
# Uses the same column name as X, so the model can match features by name.
new_employee = pd.DataFrame({
    "experience": [6]
})

# Make prediction
# Applies the learned line: 10,000 * 6 + 30,000 = 90,000.
# Returns a NumPy array: array([90000.])
prediction = model.predict(new_employee)

# prediction[0] takes the single value from the array.
# Output: Predicted Salary: $90,000.00
print(f"Predicted Salary: ${prediction[0]:,.2f}")
