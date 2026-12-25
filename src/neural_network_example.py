# Deep learning: predict whether an employee will complete training using a
# small neural network (multi-layer perceptron).
#
# This is classification: the target is a category (0 = not completed,
# 1 = completed), not a number like salary. The network is made of layers of
# neurons like the one in artificial_neuron.py, but here fit() learns all the
# weights from data instead of us choosing them by hand.

# Pandas for the data table; MLPClassifier is scikit-learn's neural network,
# StandardScaler rescales features, Pipeline chains steps together.
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Step 1: Create employee training data
# Eight past employees with three facts each, and whether they completed
# training. Employees with more hours, higher scores and more assignments
# completed (1); the others didn't (0).
df = pd.DataFrame(
    {
        "training_hours": [2, 4, 6, 8, 10, 12, 15, 20],
        "assessment_score": [30, 40, 45, 50, 60, 65, 75, 90],
        "assignments": [1, 2, 3, 4, 5, 6, 7, 9],
        "completed": [0, 0, 0, 0, 1, 1, 1, 1],
    }
)

# Step 2: Select features
# Three column names -> DataFrame (2D table), shape (8, 3).
X = df[["training_hours", "assessment_score", "assignments"]]

# Step 3: Select target
# One column -> Series (1D), shape (8,). Values are the classes 0 and 1.
y = df["completed"]

# Step 4: Create preprocessing and model pipeline
# Data flows through the steps in order: X -> scaler -> classifier.
model = Pipeline(
    [
        # StandardScaler rescales each feature to mean 0 and spread 1, so
        # assessment_score (30–90) doesn't dominate assignments (1–9) just
        # because its numbers are bigger. Neural networks are sensitive to this.
        ("scaler", StandardScaler()),
        (
            "classifier",
            MLPClassifier(
                # Two hidden layers: 8 neurons, then 4 neurons.
                # Network shape: 3 inputs -> 8 -> 4 -> output (0 or 1).
                hidden_layer_sizes=(8, 4),
                # Each neuron uses ReLU: max(0, value), as in artificial_neuron.py.
                activation="relu",
                # Optimization method that adjusts the weights; lbfgs works
                # well on small datasets.
                solver="lbfgs",
                # Maximum number of training iterations.
                max_iter=2000,
                # Starting weights are random; a fixed seed gives the same
                # result on every run.
                random_state=42,
            ),
        ),
    ]
)

# Step 5: Train the neural network
# fit() first learns the scaling (mean and spread of each column) and scales X,
# then trains the network, learning all its weights and biases.
model.fit(X, y)

# Step 6: Create new employee data
# Same three column names as X. 16 hours, score 80 and 8 assignments is
# similar to the employees who completed training.
new_employee = pd.DataFrame(
    {"training_hours": [16], "assessment_score": [80], "assignments": [8]}
)

# Step 7: Predict training completion
# The pipeline scales the new data with the scaling learned in fit(), then
# the network predicts a class: array([1]).
prediction = model.predict(new_employee)

# Step 8: Display result
# prediction[0] is the class for the first (only) employee.
# Output: Prediction: Training completed
if prediction[0] == 1:
    print("Prediction: Training completed")
else:
    print("Prediction: Training not completed")

# Step 9: Display predicted probabilities
# predict_proba() returns one row per employee and one column per class:
# [[P(not completed), P(completed)]].
probabilities = model.predict_proba(new_employee)

# Output: Class probabilities: [[2.22044605e-16 1.00000000e+00]]
# e-16 means x 10^-16, so this is ~0% not completed and 100% completed.
# Format it readably with: f"{probabilities[0][1]:.1%}" -> 100.0%
# With only 8 perfectly separated examples the network is overconfident;
# real data is messier (see Module 54 — probability calibration).
print("Class probabilities:", probabilities)
