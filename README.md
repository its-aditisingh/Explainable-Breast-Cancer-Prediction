# Explainable Breast Cancer Prediction System

### An Explainable Machine Learning Framework for Breast Cancer Diagnosis Support

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-orange.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Deployment-Streamlit-red.svg)](https://streamlit.io/)

**Live Application:** https://explainable-breast-cancer-prediction-szxrv4q8qkfjmwxcydntfq.streamlit.app/

**GitHub Repository:** https://github.com/its-aditisingh/Explainable-Breast-Cancer-Prediction

---

## 1. Project Overview

The **Explainable Breast Cancer Prediction System** is a machine learning-based research and educational project developed to investigate breast cancer classification while emphasizing model interpretability and transparency.

The system uses the Wisconsin Diagnostic Breast Cancer (WDBC) dataset to classify breast tumour observations into two categories:

- **Benign:** Non-malignant tumour.
- **Malignant:** Malignant tumour.

Rather than relying on a single predictive algorithm, the project implements and evaluates three machine learning models: Logistic Regression, Support Vector Machine (SVM), and HistGradientBoosting.

An additional focus is placed on Explainable Artificial Intelligence (XAI) through SHAP (SHapley Additive exPlanations). SHAP is used to examine feature contributions and understand how individual model predictions are influenced by input characteristics.

The trained models are integrated into an interactive Streamlit application, allowing users to explore predictions, compare model performance, and examine model explanations.

**The central objective is to combine predictive performance with interpretability, making the model's decision-making process more transparent and understandable.**

## 2. Research Objectives

The major objectives of this project are:

1. To develop machine learning models for binary breast cancer classification.
2. To investigate the predictive performance of different machine learning algorithms.
3. To optimize model configurations using hyperparameter tuning and cross-validation.
4. To evaluate model performance using appropriate classification metrics.
5. To apply SHAP-based explainability techniques to understand feature contributions.
6. To compare the interpretability of the selected machine learning models.
7. To develop an interactive application that integrates prediction, evaluation, and explainability.

## 3. Dataset Description

The project uses the **Breast Cancer Wisconsin (Diagnostic) Dataset**, available through the UCI Machine Learning Repository.

**Dataset source:**  
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

### Dataset characteristics

| Attribute | Description |
|---|---|
| Dataset | Wisconsin Diagnostic Breast Cancer (WDBC) |
| Total observations | 569 |
| Numerical input features | 30 |
| Target variable | Diagnosis |
| Classification type | Binary classification |
| Benign observations | 357 |
| Malignant observations | 212 |

The dataset contains numerical characteristics computed from digitized images of fine needle aspirate (FNA) samples of breast masses.

The 30 input features describe characteristics of cell nuclei, including:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Concave points
- Symmetry
- Fractal dimension

These characteristics are represented through mean, standard error, and worst-value measurements.

### Target encoding

| Original label | Encoded value | Meaning |
|---|---:|---|
| B | 0 | Benign |
| M | 1 | Malignant |

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Development environment | Jupyter Notebook, VS Code |
| Data manipulation | NumPy, Pandas |
| Data visualization | Matplotlib, Seaborn, Plotly |
| Machine learning | Scikit-learn |
| Explainable AI | SHAP |
| Model serialization | Joblib |
| Web application | Streamlit |
| Version control | Git and GitHub |
| Deployment | Streamlit Community Cloud |

## 5. Machine Learning Models

Three machine learning algorithms were selected for model development, optimization, and comparative evaluation.

### 5.1 Logistic Regression

A statistical classification algorithm used as a baseline predictive model. It estimates the probability of a sample belonging to a particular class and provides a comparatively interpretable decision structure.

### 5.2 Support Vector Machine (SVM)

A supervised learning algorithm that identifies an optimal decision boundary between classes. The RBF kernel configuration was investigated during hyperparameter optimization.

### 5.3 HistGradientBoosting

A gradient boosting-based ensemble algorithm that builds a sequence of decision trees to improve predictive performance by learning from previous iterations.

### Optimized model configurations

The following configurations were obtained through hyperparameter optimization:

| Model | Optimized parameters |
|---|---|
| Logistic Regression | Solver: `lbfgs`; Class weight: `None`; C: `1` |
| SVM | Gamma: `0.001`; Class weight: `balanced`; C: `100` |
| HistGradientBoosting | Max leaf nodes: `31`; Max iterations: `400`; Learning rate: `0.05`; L2 regularization: `0.1` |

The models are implemented as preprocessing and classification pipelines to maintain consistent processing during training and prediction.

## 6. Model Optimization and Evaluation

Hyperparameter optimization was performed using cross-validation and ROC-AUC as the optimization metric.

### Best cross-validation ROC-AUC scores

| Model | Best CV ROC-AUC |
|---|---:|
| SVM | 0.995872 |
| Logistic Regression | 0.995769 |
| HistGradientBoosting | 0.994634 |

The SVM achieved the highest cross-validation ROC-AUC among the three selected models.

**Note:** These values represent the best cross-validation scores obtained during hyperparameter optimization. They should not be interpreted as independent test-set performance.

### Evaluation methodology

The project includes comparative evaluation using classification metrics and visual analysis, including:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- ROC curves
- Classification reports
- Decision-threshold analysis
- Model comparison

The evaluation process is intended to examine both predictive effectiveness and the ability to distinguish between benign and malignant observations.

## 7. Explainable Artificial Intelligence (XAI)

A major contribution of this project is the integration of explainability into the machine learning workflow.

Predictive performance alone does not explain why a model produces a particular classification. Therefore, SHAP is incorporated to investigate the contribution of individual input features to model predictions.

### SHAP-based analysis

SHAP (SHapley Additive exPlanations) is based on cooperative game theory and assigns contribution values to individual features.

The project applies SHAP-based permutation explanations to the three selected models:

- Logistic Regression
- Support Vector Machine
- HistGradientBoosting

The analysis includes:

- Extraction of SHAP values.
- Class-specific explanation analysis.
- Malignant-class SHAP value extraction.
- Feature contribution comparison across models.
- Examination of influential features in individual predictions.

The malignant class is explicitly examined to understand which features contribute towards predictions associated with malignant observations.

**The objective is to make model behaviour more transparent and to support the interpretation of machine learning predictions.**

## 8. Application Features

The trained models and explainability components are integrated into an interactive Streamlit application.

### Dashboard
Provides an overview of the project and its analytical components.

### Prediction
Allows users to provide the required tumour feature values and obtain model predictions.

### Model Comparison
Presents comparative model evaluation and performance information.

### Explainable AI
Provides SHAP-based explanations to help users understand feature contributions to model predictions.

### About
Presents information about the project, its methodology, and its technical foundation.

**Live application:**  
https://explainable-breast-cancer-prediction-szxrv4q8qkfjmwxcydntfq.streamlit.app/

## 9. Project Workflow

The overall development process follows these stages:

1. Dataset acquisition and inspection.
2. Data preprocessing and preparation.
3. Exploratory data analysis.
4. Feature and target preparation.
5. Machine learning model development.
6. Model evaluation and hyperparameter optimization.
7. Explainable AI implementation using SHAP.
8. Research-oriented comparative analysis.
9. Model serialization and integration.
10. Streamlit application development.
11. Cloud deployment.

## 10. Repository Structure

```text
Explainable-Breast-Cancer-Prediction/
│
├── app/
│   ├── app.py
│   └── components/
│       └── prediction.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── logistic_regression.pkl
│   ├── svm_model.pkl
│   └── hist_gradient_boosting.pkl
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_data_preprocessing.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   ├── 07_explainable_ai.ipynb
│   └── 08_research_analysis.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above represents the main project organization. Additional files and folders may be present in the repository.*

## 11. Installation and Execution

Follow these steps to run the application locally.

### Step 1: Clone the repository

```bash
git clone https://github.com/its-aditisingh/Explainable-Breast-Cancer-Prediction.git
```

### Step 2: Navigate to the project directory

```bash
cd Explainable-Breast-Cancer-Prediction
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit application

```bash
streamlit run app/app.py
```

The application will open locally in your web browser.

**Environment compatibility:** The serialized model artifacts were regenerated and verified using Python 3.13.9 and scikit-learn 1.7.2. Use a compatible environment when loading these model files.

## 12. Model Artifacts

The trained and optimized models are saved in Joblib format:

- `logistic_regression.pkl`
- `svm_model.pkl`
- `hist_gradient_boosting.pkl`

Each artifact contains the corresponding fitted preprocessing and classification pipeline.

These artifacts are loaded by the Streamlit application to generate predictions without requiring model retraining every time the application is launched.

## 13. Research Significance

This project explores the relationship between predictive performance and model interpretability in breast cancer classification.

By evaluating three different machine learning algorithms and incorporating SHAP-based explanations, the framework provides an approach to examining not only the predicted class but also the feature contributions associated with model decisions.

The project emphasizes:

- Comparative machine learning analysis.
- Hyperparameter optimization.
- Explainable predictive modelling.
- Feature contribution analysis.
- Interactive visualization of model behaviour.

It is intended as a research and educational prototype demonstrating the application of explainable machine learning to a healthcare-related classification problem.

## 14. Limitations and Ethical Considerations

- The system is developed using a publicly available diagnostic dataset and may not represent the diversity of real-world clinical populations.
- Model predictions are dependent on the quality, distribution, and characteristics of the training data.
- SHAP explanations describe model behaviour; they do not establish clinical causation.
- High cross-validation performance does not guarantee equivalent performance on independent clinical datasets.
- The application is not clinically validated and must not be used as a substitute for professional medical diagnosis or treatment.

**This project is intended strictly for research and educational purposes. It is not a medical diagnostic tool.**

## 15. Future Research Directions

Potential directions for further investigation include:

- Validation using independent and more diverse datasets.
- Further investigation of model robustness and generalizability.
- Comparative analysis of explainability methods.
- Investigation of feature stability across different models.
- Evaluation of prediction reliability under different data conditions.
- Further research into transparent and responsible AI applications in healthcare.

## 16. Author

**Aditi Singh**  
MCA Post-Graduate | AI/ML and Data Science Research Enthusiast

GitHub: https://github.com/its-aditisingh  
LinkedIn: https://linkedin.com/in/adyti

---

**Project:** Explainable Breast Cancer Prediction System  
**Domain:** Machine Learning | Explainable AI | Healthcare Analytics  
**Application:** https://explainable-breast-cancer-prediction-szxrv4q8qkfjmwxcydntfq.streamlit.app/
