# Module 02 — Artificial Intelligence vs Machine Learning vs Deep Learning

**Level:** Beginner
**Prerequisite:** [Module 01 — Introduction to Scikit-learn](01_introduction_to_sklearn.md)
**Code:**
[`src/rule_based_ai.py`](../../src/rule_based_ai.py) ·
[`src/machine_learning_example.py`](../../src/machine_learning_example.py) ·
[`src/artificial_neuron.py`](../../src/artificial_neuron.py) ·
[`src/neural_network_example.py`](../../src/neural_network_example.py) ·
[`tests/test_ai_fundamentals.py`](../../tests/test_ai_fundamentals.py)
**Detailed explanations:** [02_explanations.md](02_explanations.md)

In this module: the differences between AI, ML, Deep Learning, Neural Networks, Generative AI and Agentic AI, using HRFlow examples.

## 1. Relationship between AI, ML and Deep Learning

Deep Learning is a subset of Machine Learning, and Machine Learning is a subset of AI. Modern generative AI commonly uses deep learning, although other generative approaches also exist.

```
┌──────────────────────────────────────────────┐
│ Artificial Intelligence                      │
│   ┌──────────────────────────────────────┐   │
│   │ Machine Learning                     │   │
│   │   ┌──────────────────────────────┐   │   │
│   │   │ Deep Learning                │   │   │
│   │   │   ┌──────────────────────┐   │   │   │
│   │   │   │ Generative AI (most) │   │   │   │
│   │   │   └──────────────────────┘   │   │   │
│   │   └──────────────────────────────┘   │   │
│   └──────────────────────────────────────┘   │
└──────────────────────────────────────────────┘
```

| Technology              | Simple definition                                     |
| ----------------------- | ----------------------------------------------------- |
| Artificial Intelligence | Machines performing tasks that require intelligence   |
| Machine Learning        | Machines learning patterns from data                  |
| Deep Learning           | Machines learning through multilayer neural networks  |
| Generative AI           | AI generating new content                             |
| Agentic AI              | AI systems planning and executing tasks toward a goal |

## 2. What is Artificial Intelligence (AI)?

### 2.1. Definition

Artificial Intelligence is a branch of computer science that develops systems capable of performing tasks that normally require human intelligence: reasoning, decision-making, problem-solving, understanding language, recognizing images and planning.

**AI does not always require machine learning.**

### 2.2. HRFlow example — Rule-based leave approval

HRFlow leave policy:

- Employees must have enough leave balance.
- Leave requests exceeding five days require manager approval.
- Requests of five days or fewer can be automatically approved if sufficient leave is available.

`src/rule_based_ai.py`:

```python
def evaluate_leave_request(leave_balance, requested_days):

    if requested_days <= 0:
        return "Invalid request"

    if requested_days > leave_balance:
        return "Rejected: Insufficient leave balance"

    elif requested_days > 5:
        return "Manager approval required"

    else:
        return "Approved"


result = evaluate_leave_request(15, 3)

print(result)
```

Output:

```
Approved
```

### 2.3. Code explanation

| Code                                | Explanation                                 |
| ----------------------------------- | ------------------------------------------- |
| `def evaluate_leave_request(...)`   | Defines a function                          |
| `leave_balance`                     | Available employee leave days               |
| `requested_days`                    | Number of requested leave days              |
| `if requested_days <= 0`            | Validates the request                       |
| `if requested_days > leave_balance` | Checks available balance                    |
| `elif requested_days > 5`           | Checks whether manager approval is required |
| `else`                              | Handles the remaining valid requests        |
| `return`                            | Returns the decision                        |
| `print(result)`                     | Displays the decision                       |

No model training is involved — the system follows predefined rules. This is rule-based decision automation, a basic approach associated with **symbolic AI**. Ordinary conditional business logic is not necessarily considered AI by itself.

## 3. What is Machine Learning (ML)?

### 3.1. Definition

Machine Learning is a subset of AI that enables computers to learn patterns from data and make predictions without programmers explicitly defining every decision rule. Instead of writing all the rules, we provide examples from which the algorithm learns.

### 3.2. Traditional programming vs Machine Learning

```
Traditional programming:
  Data + Human-written rules → Computer program → Output / Answer

Machine learning (supervised training):
  Historical data (X) + Known answers (y) → Learning algorithm → Trained model
  New data → Trained model → Prediction
```

### 3.3. HRFlow example — Employee salary prediction

| Employee | Experience | Annual salary |
| -------- | ---------- | ------------- |
| EMP001   | 1 year     | $40,000       |
| EMP002   | 2 years    | $50,000       |
| EMP003   | 3 years    | $60,000       |
| EMP004   | 4 years    | $70,000       |
| EMP005   | 5 years    | $80,000       |
| EMP006   | 6 years    | $90,000       |

Goal: predict the salary for seven years of experience — by training a model instead of writing a rule.

`src/machine_learning_example.py`:

```python
import pandas as pd
from sklearn.linear_model import LinearRegression

# Step 1: Create historical employee data
df = pd.DataFrame(
    {
        "experience": [1, 2, 3, 4, 5, 6],
        "salary": [40000, 50000, 60000, 70000, 80000, 90000],
    }
)

# Step 2: Select input features
X = df[["experience"]]

# Step 3: Select target
y = df["salary"]

# Step 4: Create ML model
model = LinearRegression()

# Step 5: Train the model
model.fit(X, y)

# Step 6: Create new employee data
new_employee = pd.DataFrame({"experience": [7]})

# Step 7: Predict salary
prediction = model.predict(new_employee)

# Step 8: Display results
print(f"Predicted salary: ${prediction[0]:,.2f}")

print("Coefficient:", model.coef_)
print("Intercept:", model.intercept_)
```

Actual output:

```
Predicted salary: $100,000.00
Coefficient: [10000.]
Intercept: 29999.999999999993
```

The lesson expected `Intercept: 30000.0`; the tiny difference is floating-point rounding (see [02_explanations.md](02_explanations.md#why-the-intercept-is-29999999999999993-and-not-30000)).

### 3.4. Line-by-line explanation

| Code                                                 | Explanation                                                             |
| ---------------------------------------------------- | ----------------------------------------------------------------------- |
| `import pandas as pd`                                | Pandas works with structured data (employee records, CSV files, tables); `pd` is its alias |
| `from sklearn.linear_model import LinearRegression` | Imports the Linear Regression algorithm                                 |
| `df = pd.DataFrame({...})`                           | A DataFrame is a two-dimensional table of rows and columns              |
| `X = df[["experience"]]`                             | Features: the input variables used to make predictions                  |
| `y = df["salary"]`                                   | Target: the value we want to predict                                    |
| `model = LinearRegression()`                         | Creates an untrained Linear Regression estimator                        |
| `model.fit(X, y)`                                    | The model learns the relationship between experience and salary        |
| `model.predict(new_employee)`                        | Uses the learned relationship to predict a salary for a new record      |

### 3.5. What did the machine learn?

$$Salary = 30000 + 10000 \times Experience$$

The programmer did not define the $10,000 increase — the algorithm discovered it from the data.

This example demonstrates learning, not reliable real-world salary forecasting. The model has not been evaluated on independent test data.

## 4. Types of Machine Learning

```
Machine Learning
├── Supervised     (labeled data)    → Regression, Classification
├── Unsupervised   (unlabeled data)  → Clustering, Dimensionality reduction
└── Reinforcement  (reward signals)  → Agent, Environment
```

| Type                     | Definition                                     | HRFlow example                   |
| ------------------------ | ---------------------------------------------- | -------------------------------- |
| Supervised learning      | Learns from labeled data                       | Salary prediction                |
| Unsupervised learning    | Discovers patterns without target labels       | Workforce segmentation           |
| Reinforcement learning   | Learns actions through interaction and rewards | Simulated resource scheduling    |
| Semi-supervised learning | Uses labeled and unlabeled data                | Employee feedback classification |
| Self-supervised learning | Creates learning targets from the data itself  | Language model pretraining       |

Scikit-learn focuses on supervised and unsupervised learning and includes some semi-supervised algorithms. It is not a general-purpose reinforcement learning framework. Covered in detail in Module 03.

## 5. What is Deep Learning (DL)?

### 5.1. Definition

Deep Learning is a subset of Machine Learning that uses artificial neural networks with multiple processing layers to learn complex patterns. It is particularly useful for images, speech, video, natural language and complex unstructured data.

### 5.2. What is an Artificial Neural Network?

An Artificial Neural Network (ANN) is a mathematical computing model made of interconnected processing units called artificial neurons, loosely inspired by biological neural networks. It typically has an input layer, one or more hidden layers and an output layer.

```
Input layer            Hidden layers           Output layer
training hours   ─┐
assessment score ─┼──→  ●●●●  ──→  ●●  ──→   training outcome
completed tasks  ─┘
```

| Layer        | Definition                      | HRFlow example                            |
| ------------ | ------------------------------- | ----------------------------------------- |
| Input layer  | Receives input features         | Training hours, scores, tasks             |
| Hidden layer | Learns internal representations | Relationships between training activities |
| Output layer | Produces the final prediction   | Training outcome                          |

## 6. Important Deep Learning definitions

| Term                | Easy definition                                                   |
| ------------------- | ----------------------------------------------------------------- |
| Neuron              | A mathematical processing unit                                    |
| Weight              | A learned value controlling an input's influence                  |
| Bias                | A learned adjustment added to the weighted inputs                 |
| Activation function | Transforms a neuron's calculated value                            |
| ReLU                | Returns zero for negative inputs and the input otherwise          |
| Sigmoid             | Converts a value into a number between 0 and 1                    |
| Forward propagation | Passes data through the network to generate a prediction          |
| Loss function       | Measures how wrong a prediction is                                |
| Backpropagation     | Calculates gradients of the loss with respect to model parameters |
| Optimizer           | Updates weights and biases to reduce loss                         |
| Gradient descent    | Optimization method that uses gradients to reduce loss            |
| Epoch               | One complete pass through the training dataset                    |
| Batch               | A group of samples processed together                             |
| Learning rate       | Controls the size of parameter updates                            |
| Tensor              | A multidimensional array                                          |
| Architecture        | The arrangement of network layers and connections                 |
| Inference           | Using a trained neural network to make predictions                |

Focus on what each component does; the formulas come later.

## 7. How does an artificial neuron work?

A neuron multiplies inputs by weights, adds a bias and applies an activation function:

$$z = x_1w_1 + x_2w_2 + b$$

$$Output = Activation(z)$$

### 7.1. HRFlow example — training readiness score

| Variable                    | Value |
| --------------------------- | ----- |
| Training hours (x₁)         | 20    |
| Completed tasks (x₂)        | 5     |
| Training hours weight (w₁)  | 2     |
| Completed tasks weight (w₂) | 4     |
| Bias (b)                    | 10    |

$$z = (20 \times 2) + (5 \times 4) + 10 = 70$$

$$ReLU(z) = \max(0, z) = 70$$

### 7.2. Python implementation without a library

`src/artificial_neuron.py`:

```python
def relu(value):
    return max(0, value)


def artificial_neuron(x1, x2, w1, w2, bias):

    weighted_sum = (x1 * w1) + (x2 * w2) + bias

    output = relu(weighted_sum)

    return output


result = artificial_neuron(x1=20, x2=5, w1=2, w2=4, bias=10)

print("Neuron output:", result)
```

Output:

```
Neuron output: 70
```

| Code                 | Explanation                     |
| -------------------- | ------------------------------- |
| `def relu(value)`    | Creates an activation function  |
| `max(0, value)`      | Prevents negative output        |
| `x1`, `x2`           | Input features                  |
| `w1`, `w2`           | Weights                         |
| `bias`               | Adjustment value                |
| `weighted_sum`       | Calculates the combined inputs  |
| `relu(weighted_sum)` | Applies the activation function |
| `return output`      | Returns the neuron result       |

This is a manually configured neuron, not a trained model — in a trained network, the learning algorithm finds the weights and bias.

## 8. Activation functions

Activation functions introduce nonlinear behavior, letting neural networks learn complex relationships.

| Function          | Formula                       | Range   | Typical use                    |
| ----------------- | ----------------------------- | ------- | ------------------------------ |
| ReLU              | $f(x) = \max(0, x)$           | 0 to ∞  | Hidden layers                  |
| Sigmoid           | $f(x) = \frac{1}{1 + e^{-x}}$ | 0 to 1  | Binary classification outputs  |
| Tanh              | $f(x) = \tanh(x)$             | −1 to 1 | Hidden layers                  |
| Linear / Identity | $f(x) = x$                    | −∞ to ∞ | Regression outputs             |

```python
import math


def relu(x):
    return max(0, x)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def tanh(x):
    return math.tanh(x)


def identity(x):
    return x


print("ReLU:", relu(-2))
print("Sigmoid:", round(sigmoid(2), 4))
print("Tanh:", round(tanh(2), 4))
print("Identity:", identity(2))
```

Output:

```
ReLU: 0
Sigmoid: 0.8808
Tanh: 0.964
Identity: 2
```

## 9. Build a neural network using Scikit-learn

| Estimator       | Purpose        |
| --------------- | -------------- |
| `MLPClassifier` | Classification |
| `MLPRegressor`  | Regression     |

MLP stands for **Multilayer Perceptron**: a feedforward neural network with one or more hidden layers. Scikit-learn is good for learning neural network fundamentals; PyTorch and TensorFlow are better for large-scale deep learning.

### 9.1. HRFlow training completion prediction

Predict whether a synthetic employee will complete a training program.

- **Features:** training hours, assessment score, completed assignments
- **Target:** `0` = not completed, `1` = completed

| Training hours | Assessment score | Assignments | Completed |
| -------------- | ---------------- | ----------- | --------- |
| 2              | 30               | 1           | 0         |
| 4              | 40               | 2           | 0         |
| 6              | 45               | 3           | 0         |
| 8              | 50               | 4           | 0         |
| 10             | 60               | 5           | 1         |
| 12             | 65               | 6           | 1         |
| 15             | 75               | 7           | 1         |
| 20             | 90               | 9           | 1         |

### 9.2. Complete Python code

`src/neural_network_example.py`:

```python
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Step 1: Create employee training data
df = pd.DataFrame(
    {
        "training_hours": [2, 4, 6, 8, 10, 12, 15, 20],
        "assessment_score": [30, 40, 45, 50, 60, 65, 75, 90],
        "assignments": [1, 2, 3, 4, 5, 6, 7, 9],
        "completed": [0, 0, 0, 0, 1, 1, 1, 1],
    }
)

# Step 2: Select features
X = df[["training_hours", "assessment_score", "assignments"]]

# Step 3: Select target
y = df["completed"]

# Step 4: Create preprocessing and model pipeline
model = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "classifier",
            MLPClassifier(
                hidden_layer_sizes=(8, 4),
                activation="relu",
                solver="lbfgs",
                max_iter=2000,
                random_state=42,
            ),
        ),
    ]
)

# Step 5: Train the neural network
model.fit(X, y)

# Step 6: Create new employee data
new_employee = pd.DataFrame(
    {"training_hours": [16], "assessment_score": [80], "assignments": [8]}
)

# Step 7: Predict training completion
prediction = model.predict(new_employee)

# Step 8: Display result
if prediction[0] == 1:
    print("Prediction: Training completed")
else:
    print("Prediction: Training not completed")

# Step 9: Display predicted probabilities
probabilities = model.predict_proba(new_employee)

print("Class probabilities:", probabilities)
```

Actual output (scikit-learn 1.10.0):

```
Prediction: Training completed
Class probabilities: [[2.22044605e-16 1.00000000e+00]]
```

### 9.3. Line-by-line explanation

**`from sklearn.neural_network import MLPClassifier`** — imports the Multilayer Perceptron classifier.

**`from sklearn.preprocessing import StandardScaler`** — transforms numerical features to approximately zero mean and unit variance on the training data. Needed because the features have different ranges:

| Feature          | Example range |
| ---------------- | ------------- |
| Training hours   | 2–20          |
| Assessment score | 30–90         |
| Assignments      | 1–9           |

Scaling helps neural networks train more effectively. Covered in Module 15.

**`from sklearn.pipeline import Pipeline`** — combines preprocessing and model steps into one object. Covered in Module 20.

```
Raw employee data → StandardScaler (scale features) → MLPClassifier (learn and classify) → Prediction
```

| Setting                     | Meaning                                                                                  |
| --------------------------- | ---------------------------------------------------------------------------------------- |
| `hidden_layer_sizes=(8, 4)` | Two hidden layers: 3 input features → 8 neurons → 4 neurons → 1 binary output             |
| `activation="relu"`         | ReLU activation in the hidden layers                                                     |
| `solver="lbfgs"`            | Numerical optimizer that works well on small datasets (others: `adam`, `sgd`)            |
| `max_iter=2000`             | Maximum number of solver iterations                                                      |
| `random_state=42`           | Fixes random number generation for reproducible results (42 is arbitrary)                |

- **`model.fit(X, y)`** — the pipeline fits the scaler, transforms the data, then trains the network on the transformed features.
- **`model.predict(new_employee)`** — returns the predicted class.
- **`model.predict_proba(new_employee)`** — returns estimated probabilities per class: `[[P(not completed), P(completed)]]`. Here ≈ 0% and 100%.

These probabilities are not guaranteed to reflect real-world likelihoods, especially with such a small dataset — this tiny, perfectly separated dataset makes the network overconfident. Probability calibration is covered in Module 54.

## 10. Machine Learning vs Deep Learning

| Feature             | Machine Learning                       | Deep Learning                                   |
| ------------------- | -------------------------------------- | ----------------------------------------------- |
| Definition          | Learning patterns from data            | Learning using multilayer neural networks       |
| Dataset size        | Often works well with smaller datasets | Often benefits from larger datasets             |
| Feature engineering | Frequently manual                      | Can learn complex representations automatically |
| Hardware            | CPU often sufficient                   | GPU often beneficial                            |
| Training time       | Often shorter                          | Can be significantly longer                     |
| Interpretability    | Some models are easy to interpret      | Often more difficult                            |
| Structured data     | Frequently an excellent choice         | Also possible                                   |
| Images and audio    | Often requires feature extraction      | Particularly effective                          |
| Libraries           | Scikit-learn, XGBoost                  | PyTorch, TensorFlow                             |
| HRFlow example      | Salary forecasting                     | Document understanding                          |

### 10.1. When should you use which?

| HRFlow requirement               | Recommended starting approach     |
| -------------------------------- | --------------------------------- |
| Leave policy validation          | Rule-based programming            |
| Workforce cost forecasting       | Machine Learning                  |
| Training outcome prediction      | Machine Learning                  |
| Workforce segmentation           | Machine Learning                  |
| Expense anomaly detection        | Machine Learning                  |
| Scanned document recognition     | Deep Learning-based OCR           |
| Speech transcription             | Deep Learning                     |
| Employee handbook summarization  | Generative AI                     |
| HR knowledge-base chatbot        | Generative AI with RAG            |
| Multi-step onboarding assistance | Workflow automation or Agentic AI |

For structured HRFlow CSV datasets, start with Scikit-learn. Don't use deep learning just because it's more advanced.

## 11. What is Generative AI?

### 11.1. Definition

Generative AI refers to AI systems that learn patterns and distributions from data to generate new content: text, images, code, audio, video and documents. Examples include GPT, Claude, Gemini and Llama language models.

### 11.2. HRFlow example

An HR specialist asks: *"Generate a welcome email for a newly hired software engineer."* A generative AI model produces a new email from the instructions. Traditional ML predicts a number or category; Generative AI can produce a whole document.

| Traditional ML              | Generative AI                               |
| --------------------------- | ------------------------------------------- |
| Predict training completion | Generate a training plan                    |
| Classify employee feedback  | Summarize employee feedback                 |
| Predict workforce costs     | Generate a workforce cost report            |
| Detect unusual expenses     | Generate an explanation of flagged expenses |
| Classify documents          | Answer questions about documents            |

### 11.3. Important Generative AI definitions

| Term            | Definition                                                    |
| --------------- | ------------------------------------------------------------- |
| LLM             | Large Language Model trained to process and generate language |
| Token           | A unit of text processed by a model                           |
| Prompt          | Instructions or input provided to a model                     |
| Transformer     | Neural network architecture using attention mechanisms        |
| Attention       | Mechanism that helps a model weigh relevant information       |
| Embedding       | Numerical vector representing information                     |
| Vector database | Storage system designed for vector similarity search          |
| RAG             | Retrieval-Augmented Generation                                |
| Fine-tuning     | Further training a pretrained model on additional data        |
| Hallucination   | Generated information that is incorrect or unsupported        |
| Context window  | Amount of information a model can process in its context      |
| Temperature     | A setting influencing randomness in generation                |

Scikit-learn is not designed to train large language models, though it can support preprocessing, traditional NLP, classification and evaluation workflows.

## 12. What is Agentic AI?

### 12.1. Definition

Agentic AI refers to AI systems that pursue goals by planning tasks, selecting tools, executing actions, observing results and adjusting their approach. An agent may use an LLM, APIs, databases, traditional ML models and workflow tools.

### 12.2. HRFlow example — Employee onboarding agent

**Goal:** onboard a new employee. The agent plans and coordinates:

1. Retrieve employee information
2. Check required onboarding documents
3. Generate onboarding checklist
4. Prepare welcome email
5. Request HR approval
6. Execute authorized actions
7. Verify results and report status

Unlike a prediction model, an agent coordinates multiple actions — but it should still operate within authorized permissions and human approval requirements.

## 13. Important AI and ML terminology

| Term                | Definition                                                                   |
| ------------------- | ---------------------------------------------------------------------------- |
| Dataset             | Collection of observations                                                   |
| Sample              | One observation in a dataset                                                 |
| Feature             | Input variable                                                               |
| Label               | Known target value, commonly a class                                         |
| Target              | Value the model learns to predict                                            |
| Training            | Process of learning model parameters                                         |
| Testing             | Evaluating a model on held-out data                                          |
| Validation          | Evaluating models during development and selection                           |
| Inference           | Making predictions using a trained model                                     |
| Regression          | Predicting a continuous numerical value                                      |
| Classification      | Predicting a category                                                        |
| Clustering          | Grouping similar observations                                                |
| Preprocessing       | Preparing raw data for machine learning                                      |
| Encoding            | Converting categorical data into numerical representations                   |
| Scaling             | Adjusting numerical feature scales                                           |
| Feature engineering | Creating or transforming useful input variables                              |
| Parameter           | Value learned by the model                                                   |
| Hyperparameter      | Configuration controlling model behavior or training                         |
| Loss                | Measurement of prediction error used in learning                             |
| Overfitting         | Learning training-specific patterns that fail to generalize                  |
| Underfitting        | Failing to learn important patterns                                          |
| Generalization      | Performing well on unseen data                                               |
| Data leakage        | Using information that should not be available during training or prediction |
| Cross-validation    | Evaluating models across multiple data splits                                |
| Model deployment    | Making a trained model available for use                                     |
| Data drift          | Changes in the distribution of input data                                    |
| Concept drift       | Changes in the relationship between inputs and targets                       |
| MLOps               | Practices for developing, deploying and maintaining ML systems               |

## 14. End-to-end HRFlow ML lifecycle

| Step | Stage                     | Details                                  |
| ---- | ------------------------- | ---------------------------------------- |
| 1    | Business problem          | What do we want to predict?              |
| 2    | Data collection           | Employee CSV records                     |
| 3    | Data exploration          | Pandas · NumPy · Statistics              |
| 4    | Data splitting            | Training · Validation · Testing          |
| 5    | Data preprocessing        | Imputation · Encoding · Scaling          |
| 6    | Model training            | Scikit-learn algorithms                  |
| 7    | Model evaluation          | Accuracy · F1 · MAE · RMSE               |
| 8    | Model optimization        | Cross-validation · Hyperparameter tuning |
| 9    | Model persistence         | Joblib                                   |
| 10   | Model deployment          | FastAPI · Docker · AWS                   |
| 11   | Monitoring and retraining | MLflow · Drift detection · MLOps         |

## 15. Practical implementation

Continue in the same project — no new repository needed.

```bash
# Activate (this repo keeps its environment on the internal disk, not in .venv —
# see ../setup_and_troubleshooting.md)
source ~/.venvs/sklearn-hrflow/bin/activate
code .

# Create Module 02 files
touch src/rule_based_ai.py src/machine_learning_example.py
touch src/artificial_neuron.py src/neural_network_example.py

# Run the programs
uv run python src/rule_based_ai.py
uv run python src/machine_learning_example.py
uv run python src/artificial_neuron.py
uv run python src/neural_network_example.py

# Start JupyterLab
uv run jupyter lab
```

> **Notebook tip:** don't create `.ipynb` files with `touch`. An empty 0-byte file isn't valid notebook JSON, so JupyterLab shows "Unreadable Notebook". Create notebooks from JupyterLab's Launcher instead, then rename them.

## 16. Automated testing with Pytest

`tests/test_ai_fundamentals.py`:

```python
from src.artificial_neuron import artificial_neuron
from src.rule_based_ai import evaluate_leave_request


def test_leave_approval():
    result = evaluate_leave_request(15, 3)
    assert result == "Approved"


def test_leave_rejection():
    result = evaluate_leave_request(5, 10)
    assert result == "Rejected: Insufficient leave balance"


def test_manager_approval():
    result = evaluate_leave_request(15, 7)
    assert result == "Manager approval required"


def test_invalid_leave_request():
    result = evaluate_leave_request(15, 0)
    assert result == "Invalid request"


def test_artificial_neuron():
    result = artificial_neuron(20, 5, 2, 4, 10)
    assert result == 70


def test_negative_neuron_output():
    result = artificial_neuron(1, 1, -2, -3, 0)
    assert result == 0
```

Run from the project root:

```bash
uv run pytest -v
# or, as in the lesson:
uv run python -m pytest tests/test_ai_fundamentals.py -v
```

Output:

```
tests/test_ai_fundamentals.py::test_leave_approval PASSED                [ 16%]
tests/test_ai_fundamentals.py::test_leave_rejection PASSED               [ 33%]
tests/test_ai_fundamentals.py::test_manager_approval PASSED              [ 50%]
tests/test_ai_fundamentals.py::test_invalid_leave_request PASSED         [ 66%]
tests/test_ai_fundamentals.py::test_artificial_neuron PASSED             [ 83%]
tests/test_ai_fundamentals.py::test_negative_neuron_output PASSED        [100%]

============================== 6 passed in 0.02s ===============================
```

Plain `uv run pytest` needs `pythonpath = ["."]` in `pyproject.toml` to find `src` — see [02_explanations.md](02_explanations.md#5-automated-tests--teststest_ai_fundamentalspy).

| Term               | Meaning                                                        |
| ------------------ | -------------------------------------------------------------- |
| Unit test          | Tests a small component independently                          |
| Pytest             | Python testing framework                                       |
| Assertion          | Verifies that an actual result matches an expected result      |
| Test case          | A specific scenario being tested                               |
| Regression testing | Ensures existing functionality continues working after changes |

## 17. Interview questions and answers

**Q1. What is Artificial Intelligence?**
A field of computer science focused on developing systems capable of performing tasks that normally require human intelligence, including reasoning, planning and problem-solving.

**Q2. What is Machine Learning?**
A subset of AI that enables systems to learn patterns from data and make predictions without explicitly programming every rule.

**Q3. What is Deep Learning?**
A subset of Machine Learning that uses multilayer artificial neural networks to learn complex patterns and representations.

**Q4. What is the difference between AI, ML and DL?**
AI is the broad field of intelligent systems. ML is an approach within AI that learns from data. DL is an approach within ML that uses multilayer neural networks.

**Q5. Can AI exist without Machine Learning?**
Yes. Rule-based expert systems, search algorithms and planning systems can perform AI tasks without learning from data.

**Q6. What is an artificial neural network?**
A mathematical model of interconnected artificial neurons that transform inputs into outputs using learned weights and biases.

**Q7. What is a neuron?**
A processing unit that calculates a weighted sum of inputs, adds a bias and applies an activation function.

**Q8. What is a hidden layer?**
An intermediate layer that transforms input information into learned representations.

**Q9. What is an activation function?**
A function that transforms a neuron's output. Nonlinear activation functions let neural networks learn complex relationships.

**Q10. What is the difference between a weight and a bias?**
A weight controls an input's influence on a neuron. A bias adjusts the neuron's weighted sum independently of the input values.

**Q11. What is backpropagation?**
It calculates the gradients of the loss function with respect to the network's parameters so an optimizer can update them.

**Q12. What is an epoch?**
One complete pass through the training dataset.

**Q13. What is a loss function?**
A measure of the discrepancy between model predictions and expected results.

**Q14. What is an optimizer?**
An algorithm that updates model parameters to minimize the loss function.

**Q15. What is the difference between a parameter and a hyperparameter?**
Parameters are learned during training (weights, biases). Hyperparameters are configuration settings (learning rate, hidden layer size, tree depth).

**Q16. What is Generative AI?**
AI that creates new content — text, images, code or audio — using patterns learned from data.

**Q17. What is Agentic AI?**
Systems that pursue goals by planning, selecting tools, executing tasks and evaluating results.

**Q18. Does Scikit-learn support Deep Learning?**
It provides basic multilayer neural networks through `MLPClassifier` and `MLPRegressor`, but PyTorch and TensorFlow are more appropriate for large-scale deep learning.

**Q19. When would you choose traditional ML over Deep Learning?**
For structured tabular data, especially when datasets are relatively small, interpretability matters and computational resources are limited.

**Q20. How would you use AI and ML in HRFlow?**
Rule-based programming for business policy validation, Scikit-learn for workforce analytics and forecasting, deep learning for document recognition, Generative AI for knowledge-base assistance, and authorized AI agents for coordinating onboarding workflows.

## 18. Practice quiz

1. Which is the broadest field? — Deep Learning / Artificial Intelligence / Machine Learning
2. Which method trains on historical employee salary data? — Machine Learning / Hard-coded rules / Manual calculation
3. What does `fit()` do? — Deletes a model / Makes a prediction / Trains a model
4. What is the output of `ReLU(-10)`? — −10 / 0 / 10
5. What does `hidden_layer_sizes=(8, 4)` mean? — 12 input features / Two hidden layers with 8 and 4 neurons / Eight layers with four neurons each
6. Which is a learned model parameter? — Random state / Maximum iterations / Weight
7. Which technology generates an employee welcome email? — Generative AI / StandardScaler / K-Means
8. Which is a good starting point for tabular salary prediction? — Scikit-learn Linear Regression / Large Language Model / Image recognition
9. What does an AI agent typically do? — Only stores data / Plans and executes tasks toward a goal / Only scales numerical features
10. Does successful training prove a model will work on unseen data? — Yes, always / Only for neural networks / No, independent evaluation is needed

<details>
<summary>Answers</summary>

1. Artificial Intelligence
2. Machine Learning
3. Trains a model
4. 0
5. Two hidden layers with 8 and 4 neurons
6. Weight
7. Generative AI
8. Scikit-learn Linear Regression
9. Plans and executes tasks toward a goal
10. No, independent evaluation is needed

</details>

## 19. Practice exercises

- [ ] Explain AI, ML and Deep Learning in your own words.
- [x] Create and execute `rule_based_ai.py`.
- [ ] Change the leave approval limit from 5 to 7 days.
- [x] Train the salary prediction model.
- [ ] Predict salary for 10 years of experience.
- [x] Implement an artificial neuron without Scikit-learn.
- [x] Experiment with positive and negative weights.
- [ ] Implement ReLU, Sigmoid and Tanh.
- [x] Train the MLPClassifier model.
- [ ] Change the neural network hidden layers to (16, 8, 4).
- [ ] Compare predictions for different synthetic training records.
- [x] Execute all six Pytest tests.
- [ ] Complete the interview questions and practice quiz.
- [x] Commit Module 02 to Git.

## 20. Summary to memorize

| Concept       | Remember this                             |
| ------------- | ----------------------------------------- |
| AI            | Performs intelligent tasks                |
| ML            | Learns from data                          |
| DL            | Learns through multilayer neural networks |
| Generative AI | Generates new content                     |
| Agentic AI    | Plans and executes tasks                  |
| Feature       | Input                                     |
| Target        | Expected output                           |
| Weight        | Input influence                           |
| Bias          | Adjustment                                |
| Activation    | Transforms neuron output                  |
| Loss          | Measures prediction error                 |
| Optimizer     | Updates parameters                        |
| Training      | Learning                                  |
| Inference     | Predicting                                |

**The most important interview answer:**

> Artificial Intelligence is the broad field of building intelligent systems. Machine Learning is a subset of AI that learns patterns from data. Deep Learning is a subset of Machine Learning that uses multilayer neural networks to learn complex representations. In HRFlow, I use Scikit-learn for structured workforce analytics and prediction, while deep learning and Generative AI can support document understanding and intelligent knowledge-base applications.

---

**Next:** Module 03 — Supervised, Unsupervised and Reinforcement Learning
