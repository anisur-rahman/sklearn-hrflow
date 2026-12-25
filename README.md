# HRFlow — Intelligent Workforce Analytics and Machine Learning Platform

**Scikit-learn (sklearn): Beginner to Advanced — HRFlow ML Engineering**

Learn scikit-learn from scratch through to advanced machine learning engineering by building one practical project: HRFlow. Every concept includes:

- a definition
- an easy HR-related example
- Python code with line-by-line explanations
- expected output
- practical applications
- interview questions

Instead of learning algorithms in isolation, the project gradually builds a complete machine learning application that can later be integrated with the HRFlow React, FastAPI and MLOps project.

> **Note:** All data is synthetic and for educational purposes only. This project does not use real employee records and is not intended for automated employment decisions.

## Objective

Build an end-to-end machine learning platform using synthetic employee data to analyze workforce trends, make predictions, evaluate models, and deploy trained models.

## Business use cases

| ML project                     | Algorithm             | ML type                  |
| ------------------------------ | --------------------- | ------------------------ |
| Salary prediction              | Linear Regression     | Regression               |
| Training cost prediction       | Polynomial Regression | Regression               |
| Workforce cost forecasting     | Ridge, Lasso          | Regression               |
| Employee attrition analysis    | Logistic Regression   | Classification           |
| Employee survey classification | KNN                   | Classification           |
| Training completion prediction | Decision Tree         | Classification           |
| Employee attrition analysis    | Random Forest         | Classification           |
| Employee feedback analysis     | Naive Bayes           | Classification           |
| Training outcome prediction    | SVM                   | Classification           |
| Workforce segmentation         | K-Means               | Clustering               |
| Employee group discovery       | DBSCAN                | Clustering               |
| Workforce data visualization   | PCA                   | Dimensionality reduction |
| Unusual expense detection      | Isolation Forest      | Anomaly detection        |
| Workforce prediction           | Gradient Boosting     | Ensemble learning        |

## Technology stack

| Technology     | Purpose                  |
| -------------- | ------------------------ |
| Python 3.12    | Programming language     |
| Scikit-learn   | Machine learning         |
| NumPy          | Numerical computation    |
| Pandas         | Data manipulation        |
| Matplotlib     | Data visualization       |
| Seaborn        | Statistical visualization|
| JupyterLab     | Interactive development  |
| Joblib         | Model serialization      |
| Pytest         | Automated testing        |
| FastAPI        | Model inference API      |
| Pydantic       | Input validation         |
| React          | Frontend dashboard       |
| MLflow         | Experiment tracking      |
| DVC            | Dataset versioning       |
| Docker         | Containerization         |
| GitHub Actions | CI/CD                    |
| AWS            | Cloud deployment         |

## End-to-end architecture

```mermaid
flowchart TD
    A["HRFlow Employee Dataset<br/>5,000 synthetic employee records · CSV"]
    B["Data Collection & Exploration<br/>Pandas · NumPy · EDA"]
    C["Data Preprocessing<br/>Missing values · Encoding · Scaling · Feature engineering"]
    D["Training Dataset<br/>80%"]
    E["Testing Dataset<br/>20%"]
    F["Scikit-learn ML Models<br/>Regression · Classification · Clustering · Ensembles"]
    G["Model Evaluation & Optimization<br/>Metrics · Cross-validation · Hyperparameter tuning"]
    H["Model Persistence & Deployment<br/>Joblib · FastAPI · Docker · AWS"]
    I["HRFlow React Dashboard<br/>Predictions · Reports · Analytics"]
    J["MLOps & Monitoring<br/>MLflow · DVC · CI/CD · Data drift · Model retraining"]

    A --> B --> C
    C --> D
    C --> E
    D --> F
    E --> G
    F --> G --> H --> I --> J
```

## Learning roadmap

60 modules, from beginner to production-level machine learning. Notes for each completed module are in [`docs/modules/`](docs/modules/).

**Progress: 2 / 60**

### Phase 1 — Machine learning fundamentals

| Module | Topics                                                         | Status |
| ------ | -------------------------------------------------------------- | ------ |
| 01     | [Introduction to Scikit-learn](docs/modules/01_introduction_to_sklearn.md) · [explanations](docs/modules/01_explanations.md) | ✅     |
| 02     | [Artificial intelligence vs ML vs deep learning](docs/modules/02_ai_vs_ml_vs_dl.md) · [explanations](docs/modules/02_explanations.md) | ✅     |
| 03     | Supervised, unsupervised and reinforcement learning            |        |
| 04     | Features, labels, samples and datasets                         |        |
| 05     | Mean, median, variance and standard deviation                  |        |
| 06     | Covariance and correlation                                     |        |
| 07     | Estimators, transformers and predictors                        |        |
| 08     | `fit()`, `transform()`, `fit_transform()`, `predict()`, `score()` |     |

### Phase 2 — Data preparation

| Module | Topics                                                       | Status |
| ------ | ------------------------------------------------------------ | ------ |
| 09     | Generate 5,000 synthetic HRFlow employee records             |        |
| 10     | Exploratory data analysis (EDA)                              |        |
| 11     | Training, validation and testing datasets                    |        |
| 12     | `train_test_split()`                                         |        |
| 13     | Missing values — SimpleImputer, KNNImputer                   |        |
| 14     | Categorical encoding — OneHotEncoder, OrdinalEncoder         |        |
| 15     | Feature scaling — StandardScaler, MinMaxScaler, RobustScaler |        |
| 16     | Outliers and data cleaning                                   |        |
| 17     | Feature engineering                                          |        |
| 18     | Feature selection                                            |        |
| 19     | ColumnTransformer                                            |        |
| 20     | Scikit-learn Pipeline and data leakage                       |        |

### Phase 3 — Regression algorithms

| Module | Topics                                     | Status |
| ------ | ------------------------------------------ | ------ |
| 21     | Simple Linear Regression                   |        |
| 22     | Multiple Linear Regression                 |        |
| 23     | Polynomial Regression                      |        |
| 24     | Cost function and gradient descent         |        |
| 25     | Ridge Regression — L2 regularization       |        |
| 26     | Lasso Regression — L1 regularization       |        |
| 27     | ElasticNet Regression                      |        |
| 28     | Decision Tree Regression                   |        |
| 29     | Random Forest Regression                   |        |
| 30     | Regression evaluation — MAE, MSE, RMSE, R² |        |

### Phase 4 — Classification algorithms

| Module | Topics                                            | Status |
| ------ | ------------------------------------------------- | ------ |
| 31     | Logistic Regression                               |        |
| 32     | K-Nearest Neighbors (KNN)                         |        |
| 33     | Naive Bayes                                       |        |
| 34     | Decision Tree Classifier                          |        |
| 35     | Random Forest Classifier                          |        |
| 36     | Support Vector Machine (SVM)                      |        |
| 37     | Confusion matrix                                  |        |
| 38     | Accuracy, precision, recall and F1-score          |        |
| 39     | ROC curve, AUC and classification thresholds      |        |
| 40     | Imbalanced datasets, class weights and resampling |        |

### Phase 5 — Unsupervised learning

| Module | Topics                               | Status |
| ------ | ------------------------------------ | ------ |
| 41     | K-Means Clustering                   |        |
| 42     | Elbow method and silhouette score    |        |
| 43     | Hierarchical Clustering              |        |
| 44     | DBSCAN                               |        |
| 45     | Principal Component Analysis (PCA)   |        |
| 46     | Anomaly detection — Isolation Forest |        |

### Phase 6 — Advanced machine learning

| Module | Topics                                                        | Status |
| ------ | ------------------------------------------------------------- | ------ |
| 47     | Overfitting, underfitting and bias-variance tradeoff          |        |
| 48     | Cross-validation and StratifiedKFold                          |        |
| 49     | GridSearchCV                                                  |        |
| 50     | RandomizedSearchCV                                            |        |
| 51     | Bagging, boosting, voting and stacking                        |        |
| 52     | AdaBoost, Gradient Boosting and HistGradientBoosting          |        |
| 53     | Feature importance, permutation importance and explainability |        |
| 54     | Probability calibration and model comparison                  |        |

### Phase 7 — Production ML engineering and MLOps

| Module | Topics                                           | Status |
| ------ | ------------------------------------------------ | ------ |
| 55     | Model saving and loading with Joblib             |        |
| 56     | Complete training and inference pipelines        |        |
| 57     | FastAPI and Pydantic model deployment            |        |
| 58     | Automated testing with Pytest                    |        |
| 59     | MLflow, DVC, GitHub Actions and Docker           |        |
| 60     | AWS deployment, monitoring, drift and retraining |        |

## Completed modules

### Module 01 — Introduction to Scikit-learn

Learned the basic Scikit-learn workflow (import → create → `fit()` → `predict()`) with an HRFlow salary prediction example.

- **Topics:** what Scikit-learn and machine learning are, features vs target, why `X` is 2D, coefficient and intercept, batch prediction, using Pandas DataFrames with Scikit-learn
- **Code:** [`salary_prediction.py`](src/salary_prediction.py), [`salary_prediction_pandas.py`](src/salary_prediction_pandas.py)
- **Notes:** [lesson](docs/modules/01_introduction_to_sklearn.md) · [explanations](docs/modules/01_explanations.md)

### Module 02 — Artificial Intelligence, Machine Learning and Deep Learning

Implemented foundational AI and machine learning concepts using practical HRFlow examples.

**Topics covered**

- Artificial Intelligence and rule-based decision systems
- Machine Learning and Linear Regression
- Artificial Neural Networks
- Weights, biases and activation functions
- Multilayer Perceptron classification
- StandardScaler and Scikit-learn Pipeline
- Generative AI and Agentic AI fundamentals
- Automated unit testing with Pytest

**Practical implementations**

- Rule-based employee leave approval — [`rule_based_ai.py`](src/rule_based_ai.py)
- Employee salary prediction — [`machine_learning_example.py`](src/machine_learning_example.py)
- Artificial neuron implementation from scratch — [`artificial_neuron.py`](src/artificial_neuron.py)
- Employee training completion prediction using MLPClassifier — [`neural_network_example.py`](src/neural_network_example.py)
- Unit tests — [`test_ai_fundamentals.py`](tests/test_ai_fundamentals.py) (6 passing)

**Notes:** [lesson](docs/modules/02_ai_vs_ml_vs_dl.md) · [explanations](docs/modules/02_explanations.md)

All examples use synthetic data for educational purposes.

## Project structure

```
sklearn-hrflow/
├── docs/
│   ├── modules/                     # learning notes and explanations per module
│   └── setup_and_troubleshooting.md # environment setup and every fix
├── data/
│   ├── raw/          # original synthetic datasets (not committed)
│   └── processed/    # cleaned, feature-engineered data (not committed)
├── models/           # trained models saved with joblib (not committed)
├── notebooks/        # JupyterLab notebooks for each lesson
├── reports/          # figures and evaluation reports
├── src/              # reusable Python modules
├── tests/            # pytest tests
├── main.py
└── pyproject.toml
```

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Hit a setup problem? See [Setup and Troubleshooting](docs/setup_and_troubleshooting.md).

```bash
git clone https://github.com/anisur-rahman/sklearn-hrflow.git
cd sklearn-hrflow
uv sync                 # installs Python 3.12 dependencies, including dev tools
uv run main.py
```

Common commands:

```bash
uv run jupyter lab      # start JupyterLab
uv run pytest           # run tests
uv run ruff check .     # lint
```
