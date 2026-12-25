# Module 01 — Detailed Explanations and Suggestions

Deeper explanations of the Module 01 code, written while working through it, plus suggestions for what to watch out for. Main notes: [01_introduction_to_sklearn.md](01_introduction_to_sklearn.md).

## 1. Why `X = [[1], [2], ...]` but `y = [40000, ...]`?

They have different shapes because they play different roles.

### X is a table: rows × columns

Scikit-learn always reads `X` as a table: **one row per employee (sample)** and **one column per feature**. With one feature, it's still a table with a single column:

```python
X = [[1], [2], [3], [4], [5]]
```

| Employee | years_experience |
| -------- | ---------------- |
| 1        | 1                |
| 2        | 2                |
| 3        | 3                |
| 4        | 4                |
| 5        | 5                |

- The outer `[ ]` holds the list of rows.
- Each inner `[ ]` is one row, holding that employee's features.

It makes more sense with two features — each row just gets longer:

```python
X = [[1, 20],    # 1 year experience, 20 training hours
     [2, 35],
     [3, 10],
     [4, 50],
     [5, 40]]
```

### y is a list: one answer per employee

There is exactly one salary per employee, so a flat list is enough. The first salary belongs to the first row of `X`, and so on.

```python
y = [40000, 50000, 60000, 70000, 80000]
```

### In NumPy terms

```
X shape: (5, 1)   → 5 rows, 1 column   (2D, a matrix)
y shape: (5,)     → 5 values           (1D, a vector)
```

Capital `X` for a matrix, lowercase `y` for a vector — a maths naming convention.

### What if X is a flat list?

```python
LinearRegression().fit([1, 2, 3, 4, 5], y)
# ValueError: Expected 2D array, got 1D array instead
```

A flat list is ambiguous: 5 employees with 1 feature, or 1 employee with 5 features? Scikit-learn refuses to guess.

---

## 2. Coefficient and intercept

```python
print(f"Base Salary (Intercept): ${model.intercept_:,.2f}")   # $30,000.00
print(f"Raise per Year (Slope): ${model.coef_[0]:,.2f}")      # $10,000.00
```

The model learned the line `salary = 10,000 × years + 30,000`.

- **`intercept_`** — where the line starts: the salary at 0 years. A single number.
- **`coef_`** — the slope: the salary increase per extra year. It's an **array with one value per feature**, so `coef_[0]` gets the first (only) one. With two features you'd get `coef_[0]` for experience and `coef_[1]` for training hours.
- **Trailing underscore** — in Scikit-learn, attributes ending in `_` exist only after `fit()`. They hold what was learned from data. Reading them before `fit()` raises an error.

Check by hand: 10,000 × 6 + 30,000 = 90,000. ✓

---

## 3. Batch prediction, line by line

```python
new_employees = [[2], [4], [6], [8], [10]]
predictions = model.predict(new_employees)

for employee, salary in zip(new_employees, predictions):
    print(
        f"Experience: {employee[0]} years, "
        f"Salary: ${salary:,.2f}"
    )
```

### The new employees

Same shape as `X` — 5 rows, 1 column — because the model expects the shape it was trained on.

### Predict all at once

`predict()` applies the learned formula to every row:

| years | calculation          | salary  |
| ----- | -------------------- | ------- |
| 2     | 10,000 × 2 + 30,000  | 50,000  |
| 4     | 10,000 × 4 + 30,000  | 70,000  |
| 6     | 10,000 × 6 + 30,000  | 90,000  |
| 8     | 10,000 × 8 + 30,000  | 110,000 |
| 10    | 10,000 × 10 + 30,000 | 130,000 |

It returns one NumPy array in the same order: `array([50000., 70000., 90000., 110000., 130000.])`. The `.` means float — Scikit-learn always returns floats.

### `zip()` — pairing two lists

```
new_employees:  [2]      [4]      [6]      [8]       [10]
predictions:    50000.   70000.   90000.   110000.   130000.
```

`zip()` joins them like a zipper: `([2], 50000.)`, `([4], 70000.)`, …

### The loop

Each run unpacks one pair:

| Run | `employee` | `salary`  |
| --- | ---------- | --------- |
| 1st | `[2]`      | `50000.`  |
| 2nd | `[4]`      | `70000.`  |
| 3rd | `[6]`      | `90000.`  |
| 4th | `[8]`      | `110000.` |
| 5th | `[10]`     | `130000.` |

### The print

- `f"..."` — f-string; `{ }` is replaced by a value.
- `{employee[0]}` — `employee` is the list `[2]`; `[0]` takes the number out. Without it: `Experience: [2] years`.
- `$` — a literal dollar sign.
- `{salary:,.2f}` — `,` thousands separator, `.2f` two decimals → `50,000.00`.
- Two f-strings side by side inside `print( )` are joined into one string automatically — just a way to keep long lines readable.

**Big idea:** one `predict()` call for all rows, instead of one call per employee. With 5,000 employees in a DataFrame, it's still one `model.predict(X)`.

---

## 4. Pandas version, line by line

### Imports

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
```

`pd` is the universal short name for Pandas.

### Create the table

```python
df = pd.DataFrame({
    "experience": [1, 2, 3, 4, 5],
    "salary": [40000, 50000, 60000, 70000, 80000]
})
```

The `{ }` is a dictionary. **Each key becomes a column name; each list fills that column:**

```
   experience  salary      ← column names
0           1   40000      ← row 0
1           2   50000
2           3   60000
3           4   70000
4           5   80000
↑
index (row numbers, added automatically)
```

Compared with lists: years and salaries now sit side by side, so each row is clearly one employee.

### `X = df[["experience"]]`

Read inside-out: `["experience"]` is a *list* of column names; `df[that list]` returns those columns as a **DataFrame** — a table, even with one column. Shape `(5, 1)`.

### `y = df["salary"]`

A single column name (no inner list) returns a **Series** — one column of values. Shape `(5,)`.

| Code                 | Brackets | Returns   | Shape    | Same as                |
| -------------------- | -------- | --------- | -------- | ---------------------- |
| `df[["experience"]]` | `[[ ]]`  | DataFrame | `(5, 1)` | `[[1], [2], [3], ...]` |
| `df["salary"]`       | `[ ]`    | Series    | `(5,)`   | `[40000, 50000, ...]`  |

### Train

Identical to the list version. One extra thing: the model stores the column names in `model.feature_names_in_` → `array(['experience'])`.

### New employee

```python
new_employee = pd.DataFrame({"experience": [6]})
```

A one-row table with the **same column name** as training — the model checks that names match.

### Mixing DataFrames and lists

Training on a DataFrame and then predicting with a list still works, but warns:

```
UserWarning: X does not have valid feature names, but LinearRegression was fitted with feature names
```

With several features, a list in the wrong column order would silently give wrong predictions. **Rule: train on a DataFrame → predict on a DataFrame with the same columns.**

### Why Pandas if the result is the same?

Real data looks like this:

```python
df = pd.read_csv("data/raw/employees.csv")   # 5,000 rows, 15 columns
X = df[["experience", "age", "training_hours", "department"]]
y = df["salary"]
```

Pandas loads files in one line, selects columns by name, cleans data, and explores it (`df.head()`, `df.describe()`). Everything after `fit()` stays the same.

---

## 5. Suggestions — what this simple example skips

These are deliberately left out of Module 01 and covered in later modules:

1. **The data is a perfect straight line**, so the model is exactly right. Real salaries are noisy; error is measured with **MAE, RMSE and R²** (Module 30).
2. **No train/test split.** The model is only checked on data it trained on. Normally ~20% is held back with `train_test_split()` to test on unseen employees (Modules 11–12).
3. **Extrapolation.** 6, 8 and 10 years are outside the training range (1–5). The model just extends the line forever; real salaries usually level off. Predicting outside the training range is a common source of bad predictions.
4. **One feature only.** Real salary depends on role, department, location, education… (Module 22 — Multiple Linear Regression).

## 6. Code style used in this repo

The scripts in `src/` are commented step by step:

- A header comment says what the script does and the idea behind it.
- Each step comment explains **what** the line does and **why** (e.g. why `X` must be 2D).
- Expected values and output are written in comments (e.g. `# Output: Predicted Salary: $90,000.00`), so the file can be read without running it.
