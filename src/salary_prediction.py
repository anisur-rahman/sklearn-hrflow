# Predict an employee's salary from their years of experience
# using simple Linear Regression.
#
# Linear Regression finds the straight line that best fits the data:
#     salary = coef * years_of_experience + intercept
# For this data it learns coef = 10,000 and intercept = 30,000,
# i.e. a base salary of $30,000 plus $10,000 per year of experience.

# Import the LinearRegression class from scikit-learn's linear models module
from sklearn.linear_model import LinearRegression

# Step 1: Prepare input data (features, called X by convention)
# Years of experience for 5 employees. Each inner list is one employee (a row)
# and each value inside it is one feature (a column), so X has shape (5, 1).
# scikit-learn always expects X to be 2D, even with only one feature.
X = [[1], [2], [3], [4], [5]]

# Step 2: Prepare target data (the value we want to predict, called y)
# Salary for each employee above, in the same order: 1 year -> $40,000, etc.
# y is 1D: one number per employee.
y = [40000, 50000, 60000, 70000, 80000]

# Step 3: Create the model
# This makes an untrained LinearRegression object; it hasn't seen any data yet.
model = LinearRegression()

# Step 4: Train the model
# fit() learns the best line through the (X, y) points by minimising the
# squared differences between actual and predicted salaries.
# After this, model.coef_ is [10000.] and model.intercept_ is ~30000.
model.fit(X, y)

# Step 5: Provide new employee data
# A new employee with 6 years of experience. It must have the same 2D shape
# as X: one row, one feature.
new_employee = [[6]]

# Step 6: Make a prediction
# predict() applies the learned line: 10,000 * 6 + 30,000 = 90,000.
# It returns a NumPy array with one prediction per row, here [90000.].
prediction = model.predict(new_employee)

# Step 7: Display the result
# prediction[0] takes the first (and only) value from the array.
# The format spec ",.2f" adds thousands separators and 2 decimal places.
# Output: Predicted Salary: $90,000.00
print(f"Predicted Salary: ${prediction[0]:,.2f}")

# Step 8: Inspect what the model learned
# intercept_ is a single number: the predicted salary at 0 years of experience.
# Output: Base Salary (Intercept): $30,000.00
print(f"Base Salary (Intercept): ${model.intercept_:,.2f}")

# coef_ is an array with one slope per feature (column in X). We have one
# feature, so coef_[0] is how much salary rises per extra year of experience.
# Output: Raise per Year (Slope): $10,000.00
print(f"Raise per Year (Slope): ${model.coef_[0]:,.2f}")

# Step 9: Predict multiple employee salaries at once
# Each inner list is one new employee (a row), same 2D shape as X.
new_employees = [
    [2],
    [4],
    [6],
    [8],
    [10],
]

# predict() handles all rows in one call and returns one salary per row:
# array([ 50000.,  70000.,  90000., 110000., 130000.])
predictions = model.predict(new_employees)

# zip() pairs each employee row with its predicted salary, in order.
# employee is a list like [2], so employee[0] gets the years of experience.
# Output:
# Experience: 2 years, Salary: $50,000.00
# Experience: 4 years, Salary: $70,000.00
# Experience: 6 years, Salary: $90,000.00
# Experience: 8 years, Salary: $110,000.00
# Experience: 10 years, Salary: $130,000.00
for employee, salary in zip(new_employees, predictions):
    print(
        f"Experience: {employee[0]} years, "
        f"Salary: ${salary:,.2f}"
    )
