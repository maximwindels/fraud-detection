## Fraud Detection Using Machine Learning

### Project Overview

A fraud detection program using a kaggle dataset.

Download the dataset [here](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset?resource=download).

This project focuses on detecting fraudulent financial transactions using supervised machine learning.

Due to the high imbalance of the data, the main goal is **maximizing fraud detection (recall)** while maintaining reasonable precision.

The project covers the full ML workflow:

* Exploratory Data Analysis (EDA)
* Feature engineering
* Handling class imbalance
* Model training and evaluation
* Model comparison and persistence

---

## Dataset

The dataset contains simulated financial transactions with labels indicating whether a transaction is fraudulent.

Key characteristics:

* Extremely imbalanced target variable (~0.13% fraud)
* Multiple transaction types (TRANSFER, CASH_OUT, etc.)
* Balance information before and after transactions

Target variable:

* `isFraud` (1 = fraud, 0 = legitimate)

Identifiers such as sender and receiver IDs were excluded from modeling to  **prevent data leakage** .

---

### Exploratory Data Analysis

Key findings from EDA:

* Fraud occurs almost exclusively in `TRANSFER` and `CASH_OUT` transactions
* Fraudulent transactions tend to involve higher amounts
* Balance inconsistencies are strong indicators of fraud
* Fraud patterns evolve over time rather than occurring uniformly

EDA is provided in `eda.ipynb`.

---

### Feature Engineering

The following features were engineered to capture transactional inconsistencies:

* `errorBalanceOrig`

  Difference between expected and actual sender balance after a transaction
* `errorBalanceDest`

  Difference between expected and actual destination balance after a transaction

These features significantly improve fraud detection performance.

---

### Modeling Approach

Models evaluated:

* Logistic Regression (baseline, class-weighted)
* Random Forest (balanced)
* XGBoost (scale_pos_weight for imbalance handling)

Preprocessing:

* Numerical features standardized using `StandardScaler`
* Transaction type encoded using `OneHotEncoder`
* End-to-end pipelines implemented using `scikit-learn` `Pipeline` and `ColumnTransformer`

---

### Evaluation Strategy

Because of extreme class imbalance,  **accuracy is not a meaningful metric** .

Primary metrics:

* Recall (fraud detection rate)
* Precision (false alarm control)
* F1-score

Trade-offs between recall and precision were analyzed for each model.

---

### Results Summary

* Logistic Regression provides high recall but very low precision
* Random Forest achieves high precision but misses more fraud cases
* XGBoost offers the best balance between recall and precision

The final model choice depends on business requirements (fraud prevention vs operational cost).

---

### Model Persistence

Trained models were saved using `joblib` for reuse and deployment:

* `fraud_detection_model.pkl`
* `final_optimized_fraud_model.pkl`

---

### Limitations & Future Work

* No hyperparameter tuning was performed to keep scope controlled
* Temporal validation could improve realism
* Cost-sensitive evaluation could better reflect real-world impact
* Real-time deployment was out of scope for this project

---

### Technologies Used

* Python
* pandas, NumPy
* scikit-learn
* XGBoost
* matplotlib, seaborn
