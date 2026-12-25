# Module 02 — Detailed Explanations: AI vs Machine Learning vs Deep Learning

Detailed explanations of the Module 02 code, written while working through it.

**Code:**
[`src/rule_based_ai.py`](../../src/rule_based_ai.py) ·
[`src/machine_learning_example.py`](../../src/machine_learning_example.py) ·
[`src/artificial_neuron.py`](../../src/artificial_neuron.py) ·
[`src/neural_network_example.py`](../../src/neural_network_example.py) ·
[`tests/test_ai_fundamentals.py`](../../tests/test_ai_fundamentals.py)

## Module 02 summary

| File                          | Type                         | How it decides                         |
| ----------------------------- | ---------------------------- | -------------------------------------- |
| `rule_based_ai.py`            | AI (rule-based)              | Rules written by hand                  |
| `machine_learning_example.py` | Machine learning             | One linear rule learned from data      |
| `artificial_neuron.py`        | Deep learning building block | One neuron, weights set by hand        |
| `neural_network_example.py`   | Deep learning                | Layers of neurons, all weights learned |

---

## 1. Rule-based AI — `rule_based_ai.py`

```bash
uv run python src/rule_based_ai.py
```

Output:

```
Approved
```

### How it works

```python
def evaluate_leave_request(leave_balance, requested_days):
```

Two inputs: how many leave days the employee has left, and how many they're asking for.

The rules are checked **top to bottom**, and the first one that matches decides the answer:

| Order | Rule                             | Result                                   |
| ----- | -------------------------------- | ---------------------------------------- |
| 1     | `requested_days <= 0`            | `"Invalid request"`                      |
| 2     | `requested_days > leave_balance` | `"Rejected: Insufficient leave balance"` |
| 3     | `requested_days > 5`             | `"Manager approval required"`            |
| 4     | anything else                    | `"Approved"`                             |

With `evaluate_leave_request(15, 3)`:

1. Is 3 ≤ 0? No.
2. Is 3 > 15? No.
3. Is 3 > 5? No.
4. So it returns `"Approved"`.

### More examples

| Call                            | Result                               | Why                         |
| ------------------------------- | ------------------------------------ | --------------------------- |
| `evaluate_leave_request(15, 0)` | Invalid request                      | 0 days isn't a real request |
| `evaluate_leave_request(2, 3)`  | Rejected: Insufficient leave balance | wants 3, has only 2         |
| `evaluate_leave_request(15, 7)` | Manager approval required            | more than 5 days            |
| `evaluate_leave_request(5, 5)`  | Approved                             | exactly 5 is still ≤ 5      |

**The order matters.** If the "more than 5 days" check came before the balance check, `(2, 7)` would say "Manager approval required" even though the employee doesn't have enough days.

### Why this is "AI" but not machine learning

This is **rule-based AI**: a programmer wrote every rule (`> 5`, `> leave_balance`) by hand. The program makes decisions, but it never learns anything. Compare with `salary_prediction.py` from Module 01, where you gave the model examples and it worked out the rule `30,000 + 10,000 × years` by itself.

|                 | Rule-based AI (`rule_based_ai.py`)         | Machine learning (`salary_prediction.py`) |
| --------------- | ------------------------------------------ | ----------------------------------------- |
| Rules come from | the programmer                             | the data                                  |
| To change rules | edit the code                              | retrain with new data                     |
| Best for        | clear policies (leave rules, tax brackets) | patterns too complex to write by hand     |

---

## 2. Machine learning — `machine_learning_example.py`

```bash
uv run python src/machine_learning_example.py
```

Output:

```
Predicted salary: $100,000.00
Coefficient: [10000.]
Intercept: 29999.999999999993
```

### What it does

This is the Pandas salary example from Module 01, with two changes:

- **6 training employees instead of 5.** It adds the row `6 years → $90,000`.
- **It predicts for 7 years:** 10,000 × 7 + 30,000 = **$100,000**.

The model learns the same line as before, `salary = 10,000 × years + 30,000`, because the new row sits exactly on that line.

### Why the intercept is `29999.999999999993` and not `30000`

This isn't a bug. It comes from how computers store decimal numbers. Python uses **floating-point** numbers, which are stored in binary and can't represent every decimal exactly — much like 1/3 can't be written exactly in decimal (0.3333…). The calculation inside `fit()` picks up a tiny rounding error, here about 0.000000000007.

That's why the prediction line formats the number:

```python
print(f"Predicted salary: ${prediction[0]:,.2f}")   # rounds to 2 decimals → $100,000.00
print("Intercept:", model.intercept_)               # raw number → 29999.999999999993
```

To print it cleanly, format it the same way:

```python
print(f"Intercept: ${model.intercept_:,.2f}")       # $30,000.00
```

You'll see tiny differences like this all the time in machine learning. When comparing numbers in code or tests, check that they're **close** rather than exactly equal, for example `round(x, 2) == 30000` or `pytest.approx(30000)`.

### Why it's in Module 02

It goes with `rule_based_ai.py`:

- **`rule_based_ai.py`:** you wrote the rules (`> 5 days → manager`).
- **`machine_learning_example.py`:** you gave examples, and the model found the rule (`10,000 × years + 30,000`) by itself.

Same goal — making a decision automatically — but the rules come from different places.

---

## 3. A single artificial neuron — `artificial_neuron.py`

```bash
uv run python src/artificial_neuron.py
```

Output:

```
Neuron output: 70
```

This is a single **artificial neuron**, the basic building block of neural networks and deep learning. It works in two steps.

### Step 1: Weighted sum

```python
weighted_sum = (x1 * w1) + (x2 * w2) + bias
```

- **Inputs (`x1`, `x2`)** are the data, such as two facts about an employee.
- **Weights (`w1`, `w2`)** set how much each input matters. A bigger weight means that input counts more.
- **Bias** is a constant added at the end. It shifts the result up or down.

| Part      | Calculation  | Result |
| --------- | ------------ | ------ |
| `x1 * w1` | 20 × 2       | 40     |
| `x2 * w2` | 5 × 4        | 20     |
| `bias`    |              | 10     |
| **Sum**   | 40 + 20 + 10 | **70** |

### Step 2: Activation function (ReLU)

```python
def relu(value):
    return max(0, value)
```

**ReLU** (Rectified Linear Unit) keeps positive numbers and turns negative numbers into 0:

| Input | `relu()` output |
| ----- | --------------- |
| 70    | 70              |
| 0     | 0               |
| −15   | 0               |

70 is positive, so the output is 70.

To see ReLU do something, try a negative weight: `artificial_neuron(x1=20, x2=5, w1=-2, w2=4, bias=10)` gives −40 + 20 + 10 = −10, and ReLU turns that into 0.

### The connection to the salary model

```
Neuron:             output = x1 × w1 + x2 × w2 + bias
Linear Regression:  salary = experience × coef_ + intercept_
```

They're the same formula: **weights are coefficients, and bias is the intercept.** A neuron is a linear model plus an activation function. The activation is what lets neural networks learn curves and complex patterns, rather than only straight lines.

One big difference: here **you** chose the weights (`w1=2`, `w2=4`, `bias=10`). In a real neural network, the weights are learned from data during training, the same way `fit()` learned `coef_ = 10000`.

---

## 4. A neural network — `neural_network_example.py`

```bash
uv run python src/neural_network_example.py
```

Output:

```
Prediction: Training completed
Class probabilities: [[2.22044605e-16 1.00000000e+00]]
```

This one is a real neural network, built with scikit-learn's `MLPClassifier`. It predicts whether an employee will **complete training** (1) or not (0).

### Steps 1–3: Data

| training_hours | assessment_score | assignments | completed |
| -------------- | ---------------- | ----------- | --------- |
| 2              | 30               | 1           | 0         |
| 4              | 40               | 2           | 0         |
| 6              | 45               | 3           | 0         |
| 8              | 50               | 4           | 0         |
| 10             | 60               | 5           | 1         |
| 12             | 65               | 6           | 1         |
| 15             | 75               | 7           | 1         |
| 20             | 90               | 9           | 1         |

- **`X`** has 3 features: `df[[...]]` with 3 column names gives a table of shape `(8, 3)`.
- **`y`** is `completed`: 0 = not completed, 1 = completed.

This is **classification**: the target is a category (yes or no), not a number like salary.

### Step 4: The pipeline

A `Pipeline` chains steps together, so the data goes through each one in order:

```
X → StandardScaler → MLPClassifier → prediction
```

**`StandardScaler`** rescales each feature so they're on a similar scale (average 0, spread 1). Without it, `assessment_score` (30–90) would dominate `assignments` (1–9) just because its numbers are bigger. Neural networks are especially sensitive to this. (Covered in depth in Module 15; pipelines in Module 20.)

**`MLPClassifier`** is a multi-layer perceptron: a neural network made of layers of neurons like the one in `artificial_neuron.py`.

| Setting                     | Meaning                                                                      |
| --------------------------- | ---------------------------------------------------------------------------- |
| `hidden_layer_sizes=(8, 4)` | Two hidden layers: 8 neurons, then 4 neurons                                 |
| `activation="relu"`         | Each neuron uses ReLU, the same `max(0, value)` from the neuron file         |
| `solver="lbfgs"`            | The method used to adjust the weights; `lbfgs` works well on small datasets  |
| `max_iter=2000`             | Maximum number of training rounds                                            |
| `random_state=42`           | Starting weights are random; fixing the seed gives the same result every run |

The network's shape:

```
Input (3)          Hidden 1 (8)      Hidden 2 (4)     Output
training_hours  ─┐
assessment_score ├─→  8 neurons  ─→  4 neurons  ─→  completed? (0 or 1)
assignments     ─┘
```

**The big difference from `artificial_neuron.py`:** there you picked the weights by hand. Here `fit()` learns all of them — about 70 weights and biases — from the 8 examples.

### Steps 5–7: Train and predict

- `model.fit(X, y)` learns the scaling, scales the data, then trains the network.
- `model.predict(new_employee)` scales the new employee with **the same scaling learned from the training data**, then predicts.

The new employee has 16 hours, a score of 80 and 8 assignments — similar to the employees who completed. The prediction is `1`, shown as "Training completed".

### Step 9: The probabilities

```
[[2.22044605e-16 1.00000000e+00]]
```

`predict_proba()` returns one row per employee, with one probability per class:

| Column | Class             | Value            | In plain numbers          |
| ------ | ----------------- | ---------------- | ------------------------- |
| 0      | 0 = not completed | `2.22044605e-16` | 0.000000000000000222 ≈ 0% |
| 1      | 1 = completed     | `1.00000000e+00` | 1.0 = 100%                |

`e-16` is scientific notation: × 10⁻¹⁶, so the number is effectively zero. To print it readably:

```python
print(f"Completed: {probabilities[0][1]:.1%}")   # Completed: 100.0%
```

**Be careful with "100%."** With only 8 training examples that separate perfectly, the network becomes overconfident. Real data is messier, and you'll learn to check and fix probabilities in Module 54 (probability calibration). This is a demo, not a trustworthy model.

---

## 5. Automated tests — `tests/test_ai_fundamentals.py`

```bash
uv run pytest -v
```

Output:

```
============================= test session starts ==============================
platform darwin -- Python 3.12.12, pytest-9.2.0, pluggy-1.7.0 -- ~/.venvs/sklearn-hrflow/bin/python3
cachedir: .pytest_cache
rootdir: /Volumes/SANDISK SSD/ml/sklearn-hrflow
configfile: pyproject.toml
testpaths: tests
collecting ... collected 6 items

tests/test_ai_fundamentals.py::test_leave_approval PASSED                [ 16%]
tests/test_ai_fundamentals.py::test_leave_rejection PASSED               [ 33%]
tests/test_ai_fundamentals.py::test_manager_approval PASSED              [ 50%]
tests/test_ai_fundamentals.py::test_invalid_leave_request PASSED         [ 66%]
tests/test_ai_fundamentals.py::test_artificial_neuron PASSED             [ 83%]
tests/test_ai_fundamentals.py::test_negative_neuron_output PASSED        [100%]

============================== 6 passed in 0.02s ===============================
```

### What the tests check

Each test calls a function with known inputs and uses `assert` to check the result. If the condition is `False`, the test fails.

| Test                          | Call                                 | Expected                                 | Covers                    |
| ----------------------------- | ------------------------------------ | ---------------------------------------- | ------------------------- |
| `test_leave_approval`         | `evaluate_leave_request(15, 3)`      | `"Approved"`                             | Rule 4                    |
| `test_leave_rejection`        | `evaluate_leave_request(5, 10)`      | `"Rejected: Insufficient leave balance"` | Rule 2                    |
| `test_manager_approval`       | `evaluate_leave_request(15, 7)`      | `"Manager approval required"`            | Rule 3                    |
| `test_invalid_leave_request`  | `evaluate_leave_request(15, 0)`      | `"Invalid request"`                      | Rule 1                    |
| `test_artificial_neuron`      | `artificial_neuron(20, 5, 2, 4, 10)` | `70`                                     | 40 + 20 + 10 = 70         |
| `test_negative_neuron_output` | `artificial_neuron(1, 1, -2, -3, 0)` | `0`                                      | −2 − 3 + 0 = −5, ReLU → 0 |

Every rule in `evaluate_leave_request` has its own test, and the neuron is tested with both a positive and a negative weighted sum.

### How pytest works

- It looks for files named **`test_*.py`** and runs every function inside whose name starts with **`test_`**.
- **`-v`** (verbose) prints one line per test instead of just dots.
- **`.pytest_cache/`** is created on the first run to remember results (e.g. which tests failed last time). pytest puts its own `.gitignore` inside it, so git ignores it automatically.

### Problem: `ModuleNotFoundError: No module named 'src'`

The original command worked:

```bash
uv run python -m pytest tests/test_ai_fundamentals.py -v    # 6 passed
```

but plain `pytest` failed:

```
$ uv run pytest tests/test_ai_fundamentals.py
E   ModuleNotFoundError: No module named 'src'
ERROR tests/test_ai_fundamentals.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
```

**Why:** `python -m pytest` adds the current folder to Python's import path, so `from src.rule_based_ai import ...` works. Plain `pytest` doesn't, so Python can't find the `src` folder.

**Fix** — added to `pyproject.toml`:

```toml
[tool.pytest.ini_options]
# Add the project root to the import path so tests can "from src... import"
pythonpath = ["."]
# Where "uv run pytest" looks for tests when no path is given
testpaths = ["tests"]
```

Now all of these work:

```bash
uv run pytest -v                                         # all tests in tests/
uv run pytest tests/test_ai_fundamentals.py -v           # one file
uv run python -m pytest tests/test_ai_fundamentals.py -v # original command
```

### Suggestion: importing runs the scripts' `print()` lines

When the test imports `src/rule_based_ai.py`, Python runs the **whole file**, including the demo lines at the bottom (`result = evaluate_leave_request(15, 3)` and `print(result)`). pytest captures that output, so it's harmless here. But a script that trained a model at import time would make every test slow.

The usual fix is to wrap the demo part:

```python
if __name__ == "__main__":
    result = evaluate_leave_request(15, 3)
    print(result)
```

`__name__` is `"__main__"` only when the file is run directly (`uv run python src/rule_based_ai.py`), not when it's imported by a test — so the demo runs in the first case and is skipped in the second.

---

## Ruff notes from this module

- **`I001 Import block is un-sorted or un-formatted`** — Ruff wants imports from installed libraries (pandas, sklearn) in **one block with no blank line between them**, and sorted alphabetically:

  ```python
  import pandas as pd
  from sklearn.neural_network import MLPClassifier
  from sklearn.pipeline import Pipeline
  from sklearn.preprocessing import StandardScaler
  ```

  `uv run ruff check --fix .` sorts them automatically.

- **`EXE002 The file is executable but no shebang is present`** — caused by the exFAT SSD, not the code. exFAT can't store file permissions, so macOS marks every file as executable. Git ignores this (`core.fileMode = false`) and commits files as normal (`100644`). Skip it with `ruff check --ignore EXE002`. See [Setup and Troubleshooting](../setup_and_troubleshooting.md).
