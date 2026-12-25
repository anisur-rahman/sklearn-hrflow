# Module 01 — Introduction to Scikit-learn

**Level:** Beginner
**Practical project:** HRFlow Employee Salary Prediction
**Code:** [`src/salary_prediction.py`](../../src/salary_prediction.py), [`src/salary_prediction_pandas.py`](../../src/salary_prediction_pandas.py)

## 1. What is Scikit-learn?

Scikit-learn is an open-source Python library used to build, train, evaluate and optimize machine learning models.

Its package name is `scikit-learn`, but its Python import name is `sklearn`.

Without Scikit-learn, you would often need to implement machine learning algorithms and their mathematical calculations yourself. With Scikit-learn, you can use existing implementations:

```python
from sklearn.linear_model import LinearRegression
```

This imports a ready-to-use Linear Regression algorithm.

## 2. What can Scikit-learn do?

| Functionality            | Easy HRFlow example                         |
| ------------------------ | ------------------------------------------- |
| Regression               | Predict an employee's salary                |
| Classification           | Predict whether training will be completed  |
| Clustering               | Group similar workforce records             |
| Preprocessing            | Clean employee data                         |
| Feature selection        | Identify useful input variables             |
| Model evaluation         | Measure prediction errors                   |
| Model optimization       | Find better model settings                  |
| Dimensionality reduction | Reduce the number of input variables        |
| Anomaly detection        | Identify unusual expense records            |
| Pipelines                | Automate data processing and model training |

## 3. What is machine learning?

Machine learning is a technique that allows computers to learn patterns from existing data and use those patterns to make predictions on new data.

### Traditional programming

```python
experience = 5
salary = 30000 + experience * 10000
print(salary)
```

Output:

```
80000
```

Here, the programmer manually creates the salary calculation rule.

### Machine learning

Instead of manually writing the rule, we provide historical data:

| Experience | Salary  |
| ---------- | ------- |
| 1 year     | $40,000 |
| 2 years    | $50,000 |
| 3 years    | $60,000 |
| 4 years    | $70,000 |
| 5 years    | $80,000 |

The machine learning model learns the relationship between experience and salary:

```
Training data → Learned relationship → Prediction
```

When we provide six years of experience, the model predicts a salary of $90,000.

This is a simplified example. Real salaries depend on many more factors.

## 4. Important machine learning definitions

| Term           | Definition                               | HRFlow example                      |
| -------------- | ---------------------------------------- | ----------------------------------- |
| Dataset        | Collection of data                       | Employee records                    |
| Sample         | One observation or row                   | One employee                        |
| Feature        | Input variable                           | Years of experience                 |
| Target         | Value we want to predict                 | Salary                              |
| Algorithm      | Method used to learn patterns            | Linear Regression                   |
| Model          | Learned representation of patterns       | Trained salary predictor            |
| Training       | Learning from existing data              | Learning salary patterns            |
| Inference      | Making predictions using a trained model | Predicting a new salary             |
| Parameter      | Value learned during training            | Coefficient                         |
| Hyperparameter | Setting selected before training         | Tree depth                          |
| Evaluation     | Measuring model performance              | Prediction error                    |
| Generalization | Performing well on unseen data           | Predicting salaries for new records |

## 5. Development environment setup

```bash
uv init --python 3.12
uv add scikit-learn numpy pandas matplotlib seaborn joblib
uv add --dev jupyterlab pytest ruff
mkdir -p data/raw data/processed notebooks src models tests reports
```

Verify Scikit-learn:

```bash
uv run python -c "import sklearn; print(sklearn.__version__)"
```

> **Note for this repo:** the project lives on an exFAT external SSD, where macOS creates hidden `._*` files that break packages inside `.venv` (matplotlib fails to import). The virtual environment is therefore kept on the internal disk:
>
> ```bash
> export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/sklearn-hrflow"   # in ~/.zshenv
> source ~/.venvs/sklearn-hrflow/bin/activate                   # instead of .venv/bin/activate
> ```

## 6. Your first Scikit-learn program

`src/salary_prediction.py`:

```python
from sklearn.linear_model import LinearRegression

# Step 1: Prepare input data
X = [[1], [2], [3], [4], [5]]

# Step 2: Prepare target data
y = [40000, 50000, 60000, 70000, 80000]

# Step 3: Create the model
model = LinearRegression()

# Step 4: Train the model
model.fit(X, y)

# Step 5: Provide new employee data
new_employee = [[6]]

# Step 6: Make a prediction
prediction = model.predict(new_employee)

# Step 7: Display the result
print(f"Predicted Salary: ${prediction[0]:,.2f}")
```

Run:

```bash
uv run python src/salary_prediction.py
```

Output:

```
Predicted Salary: $90,000.00
```

## 7. Line-by-line explanation

### Import the algorithm

```python
from sklearn.linear_model import LinearRegression
```

| Code               | Meaning                           |
| ------------------ | --------------------------------- |
| `sklearn`          | Machine learning package          |
| `linear_model`     | Module containing linear models   |
| `LinearRegression` | Linear Regression estimator class |

### Features (X) — why double brackets?

```python
X = [[1], [2], [3], [4], [5]]
```

`X` holds the input features; here the only feature is years of experience. Scikit-learn expects `X` to be two-dimensional, like a table:

```
Rows    = number of employees (samples)
Columns = number of features
```

| Feature matrix X (shape `(5, 1)`) | Target vector y (shape `(5,)`) |
| --------------------------------- | ------------------------------ |
| experience: 1, 2, 3, 4, 5         | salary: 40,000 … 80,000        |

With a second feature, each row simply gets longer: `[[1, 20], [2, 35], ...]`. Passing a flat list like `[1, 2, 3, 4, 5]` raises `ValueError: Expected 2D array, got 1D array instead`, because Scikit-learn can't tell whether it means 5 samples with 1 feature or 1 sample with 5 features.

### Target (y)

```python
y = [40000, 50000, 60000, 70000, 80000]
```

`y` is the actual salary of each employee — one value per row of `X`. This is what the model learns to predict.

### Create and train the model

```python
model = LinearRegression()
model.fit(X, y)
```

`LinearRegression()` creates an untrained model. `fit()` learns the relationship:

$$Salary = 30000 + 10000 \times Experience$$

We did not provide this equation — the algorithm learned it from the data.

### Predict

```python
new_employee = [[6]]
prediction = model.predict(new_employee)
```

$$30000 + (10000 \times 6) = 90000$$

`predict()` returns a NumPy array, one value per row: `array([90000.])`.

### Display

```python
print(f"Predicted Salary: ${prediction[0]:,.2f}")
```

| Code            | Meaning                 |
| --------------- | ----------------------- |
| `f"..."`        | Python formatted string |
| `prediction[0]` | First predicted value   |
| `,`             | Thousands separator     |
| `.2f`           | Two decimal places      |

## 8. What the model learned: coefficient and intercept

```python
print(f"Base Salary (Intercept): ${model.intercept_:,.2f}")
print(f"Raise per Year (Slope): ${model.coef_[0]:,.2f}")
```

Output:

```
Base Salary (Intercept): $30,000.00
Raise per Year (Slope): $10,000.00
```

- **Coefficient (`coef_`)** — how much the prediction changes when a feature increases by one unit (holding other features constant). It is an array with one value per feature, so we use `coef_[0]`. Each extra year adds $10,000.
- **Intercept (`intercept_`)** — the prediction when all features are zero: $30,000.
- Attributes ending in `_` exist only after `fit()`; they hold what the model learned.

Simple Linear Regression: $y = mx + b$

| Symbol | Definition           | HRFlow value |
| ------ | -------------------- | ------------ |
| y      | Predicted target     | Salary       |
| x      | Input feature        | Experience   |
| m      | Coefficient or slope | 10,000       |
| b      | Intercept            | 30,000       |

## 9. Batch prediction

Scikit-learn can predict many rows in one call:

```python
new_employees = [[2], [4], [6], [8], [10]]
predictions = model.predict(new_employees)

for employee, salary in zip(new_employees, predictions):
    print(
        f"Experience: {employee[0]} years, "
        f"Salary: ${salary:,.2f}"
    )
```

Output:

```
Experience: 2 years, Salary: $50,000.00
Experience: 4 years, Salary: $70,000.00
Experience: 6 years, Salary: $90,000.00
Experience: 8 years, Salary: $110,000.00
Experience: 10 years, Salary: $130,000.00
```

- `zip()` pairs each employee row with its prediction: `([2], 50000.)`, `([4], 70000.)`, …
- `employee[0]` takes the number out of the row list `[2]`.
- **Extrapolation:** 6, 8 and 10 years are outside the training range (1–5). The model just extends the straight line, which may not hold in reality.

## 10. Using Pandas with Scikit-learn

`src/salary_prediction_pandas.py`:

```python
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({
    "experience": [1, 2, 3, 4, 5],
    "salary": [40000, 50000, 60000, 70000, 80000]
})

X = df[["experience"]]   # DataFrame, 2D, shape (5, 1)
y = df["salary"]         # Series,    1D, shape (5,)

model = LinearRegression()
model.fit(X, y)

new_employee = pd.DataFrame({"experience": [6]})
prediction = model.predict(new_employee)
print(f"Predicted Salary: ${prediction[0]:,.2f}")
```

| Code                 | Brackets | Returns   | Shape    | Same as                |
| -------------------- | -------- | --------- | -------- | ---------------------- |
| `df[["experience"]]` | `[[ ]]`  | DataFrame | `(5, 1)` | `[[1], [2], [3], ...]` |
| `df["salary"]`       | `[ ]`    | Series    | `(5,)`   | `[40000, 50000, ...]`  |

When trained on a DataFrame, the model remembers column names in `model.feature_names_in_`. Predicting with a plain list afterwards still works but warns: `X does not have valid feature names, but LinearRegression was fitted with feature names`. **Rule:** train on a DataFrame → predict on a DataFrame with the same columns.

## 11. Scikit-learn package structure

| Module                      | Purpose                          |
| --------------------------- | -------------------------------- |
| `sklearn.linear_model`      | Linear and logistic models       |
| `sklearn.tree`              | Decision trees                   |
| `sklearn.ensemble`          | Random forests and boosting      |
| `sklearn.neighbors`         | Nearest-neighbor algorithms      |
| `sklearn.svm`               | Support Vector Machines          |
| `sklearn.naive_bayes`       | Naive Bayes algorithms           |
| `sklearn.cluster`           | Clustering                       |
| `sklearn.decomposition`     | PCA and dimensionality reduction |
| `sklearn.preprocessing`     | Encoding and scaling             |
| `sklearn.impute`            | Handling missing values          |
| `sklearn.feature_selection` | Selecting useful features        |
| `sklearn.model_selection`   | Splitting, validation and tuning |
| `sklearn.metrics`           | Model evaluation                 |
| `sklearn.pipeline`          | ML pipelines                     |
| `sklearn.compose`           | Combining transformers           |
| `sklearn.datasets`          | Sample and synthetic datasets    |
| `sklearn.inspection`        | Model inspection                 |
| `sklearn.calibration`       | Probability calibration          |

## 12. Scikit-learn vs other ML libraries

| Library      | Primary purpose                   |
| ------------ | --------------------------------- |
| NumPy        | Mathematical operations           |
| Pandas       | Data manipulation                 |
| Scikit-learn | Traditional machine learning      |
| XGBoost      | Gradient-boosted machine learning |
| PyTorch      | Deep learning                     |
| TensorFlow   | Deep learning                     |
| Hugging Face | Pretrained AI and NLP models      |
| MLflow       | ML lifecycle management           |

## 13. Interview questions and answers

**Q1. What is Scikit-learn?**
An open-source Python machine learning library that provides algorithms and tools for preprocessing, regression, classification, clustering, model evaluation and optimization.

**Q2. What is the difference between `fit()` and `predict()`?**
`fit()` trains a model using historical data. `predict()` uses the trained model to make predictions on new data.

**Q3. What is the difference between X and y?**
X contains the input features; y contains the target values the model learns to predict.

**Q4. What is the difference between an algorithm and a model?**
An algorithm is the method used to learn patterns. A trained model is the result of applying that method to data.

**Q5. What is a feature?**
An input variable used by a model, such as years of experience, training hours or education level.

**Q6. What is a target variable?**
The value we want to predict, such as salary or training completion status.

**Q7. What is model training?**
The process of learning patterns and parameters from training data.

**Q8. What is inference?**
Using a trained model to make predictions on new data.

**Q9. Why does Scikit-learn expect X to be two-dimensional?**
Because tabular datasets contain rows representing samples and columns representing features.

**Q10. Can Scikit-learn be used in production?**
Yes. Trained models can be saved, loaded and deployed through applications such as FastAPI, Docker and AWS.

## 14. Practice exercises

- [x] Install Scikit-learn and verify the version.
- [x] Create the `salary_prediction.py` file.
- [ ] Predict the salary for seven years of experience.
- [ ] Predict salaries for three, six and nine years of experience.
- [x] Print the coefficient and intercept.
- [x] Rewrite the program using a Pandas DataFrame.
- [ ] Explain `fit()` and `predict()` without looking at the notes.
- [ ] Explain the difference between X and y.

## 15. Summary to memorize

Scikit-learn is a Python machine learning library. We provide input features (X) and target values (y), create a model, train it using `fit()`, and make predictions using `predict()`. The trained model learns patterns from historical data.

```python
# 1. Import
from sklearn.linear_model import LinearRegression

# 2. Create
model = LinearRegression()

# 3. Train
model.fit(X, y)

# 4. Predict
model.predict(new_data)
```

This pattern is used across many supervised Scikit-learn algorithms.

---

Official documentation: [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

**Next:** Module 02 — Artificial Intelligence vs Machine Learning vs Deep Learning
