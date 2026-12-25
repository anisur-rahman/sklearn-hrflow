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

## Project structure

```
sklearn-hrflow/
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

Requires [uv](https://docs.astral.sh/uv/).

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
