# 💳 Credit Card Fraud Detection
## Logistic Regression vs XGBoost on Imbalanced Data

---

## 📌 Overview

This project builds and evaluates machine learning models to detect fraudulent credit card transactions using a highly imbalanced dataset from Kaggle. The dataset contains transactions made by European cardholders in September 2013, covering two days of activity. Due to extreme class imbalance (0.172% fraud cases), model performance is evaluated using **Precision-Recall AUC (PR-AUC)** in addition to ROC-AUC.

---

## 📊 Dataset Description

- Total transactions: 284,807
- Fraud cases: 492 (0.172%)
- Time span: 2 days
- Features:
  - V1–V28: Principal Components from PCA transformation
  - Time: Seconds elapsed since first transaction
  - Amount: Transaction amount
  - Class: Target variable (1 = Fraud, 0 = Legitimate)

Note:
Original features are not available due to confidentiality constraints.

---

## 🎯 Objective

To compare the performance of:

- Logistic Regression
- XGBoost

for fraud detection under severe class imbalance conditions.

---

## ⚖️ Evaluation Strategy

Given the imbalance ratio, traditional accuracy is not meaningful.

Primary metrics used:

- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC (Primary metric)

---

# 🧠 Models & Results

---

## 1️⃣ Logistic Regression

### A. Baseline Model

| Metric | Value |
|--------|--------|
| Accuracy | 0.9753 |
| Precision | 0.0564 |
| Recall | 0.8737 |
| F1-Score | 0.1059 |
| ROC-AUC | 0.9657 |
| PR-AUC (Train) | 0.7573 |
| PR-AUC (Test) | 0.6719 |

Observation:
- High recall (detects most frauds)
- Very low precision (many false positives)
- Moderate PR-AUC

---

### B. Tuned Model (Grid Search)

| Metric | Value |
|--------|--------|
| Accuracy | 0.9761 |
| Precision | 0.0582 |
| Recall | 0.8737 |
| F1-Score | 0.1091 |
| ROC-AUC | 0.9662 |
| PR-AUC (Train) | 0.7621 |
| PR-AUC (Test) | 0.6574 |

Observation:
- Slight improvement in precision
- Slight drop in PR-AUC test
- Minimal performance gain from tuning

Conclusion:
Logistic Regression struggles to balance precision and recall under extreme imbalance.

---

## 2️⃣ XGBoost

### A. Baseline Model

| Metric | Value |
|--------|--------|
| Accuracy | 0.9994 |
| Precision | 0.8352 |
| Recall | 0.8000 |
| F1-Score | 0.8172 |
| ROC-AUC | 0.9660 |
| PR-AUC (Train) | 0.8535 |
| PR-AUC (Test) | 0.8004 |

Observation:
- Massive precision improvement
- Balanced recall
- Strong PR-AUC

---

### B. Tuned Model (Grid Search)

| Metric | Value |
|--------|--------|
| Accuracy | 0.9995 |
| Precision | 0.8636 |
| Recall | 0.8000 |
| F1-Score | 0.8306 |
| ROC-AUC | 0.9611 |
| PR-AUC (Train) | 0.8588 |
| PR-AUC (Test) | 0.8204 |

Observation:
- Further precision improvement
- Slight ROC-AUC decrease
- Best PR-AUC overall

---

# 🏆 Best Model

The tuned **XGBoost model** achieved the best performance:

- Precision: 0.8636
- Recall: 0.8000
- F1-Score: 0.8306
- PR-AUC (Test): 0.8204

This demonstrates that tree-based ensemble methods outperform linear models in highly imbalanced fraud detection problems.

---

## 🔎 Key Insights

- Accuracy is misleading in imbalanced datasets.
- PR-AUC is more informative than ROC-AUC.
- Logistic Regression captures fraud patterns but suffers from low precision.
- XGBoost significantly improves fraud detection with balanced precision and recall.
- Hyperparameter tuning improves precision but may slightly affect ROC-AUC.

---

## 🛠 Tools & Libraries

- Python
- pandas
- scikit-learn
- XGBoost
- matplotlib
- seaborn
