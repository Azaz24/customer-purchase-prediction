# 🧠 Customer Purchase Prediction using Logistic Regression

## 📌 Project Overview

This project builds a machine learning pipeline to predict whether a customer will make a purchase based on demographic and behavioural data.

The dataset contains real-world issues such as inconsistent formatting, missing values, and mixed data types. The goal is to clean the data, preprocess it, train a classification model, and evaluate its performance in a realistic way.

---

## 🎯 Objective

* Clean messy, real-world data
* Handle missing and inconsistent values
* Train a Logistic Regression classifier
* Predict purchase probabilities
* Identify uncertain (borderline) predictions

---

## 🧰 Tech Stack

* **Language:** Python
* **IDE:** VS Code
* **Libraries:**

  * pandas
  * numpy
  * scikit-learn

---

## 📂 Dataset Description

| Feature       | Description                                 |
| ------------- | ------------------------------------------- |
| age           | Customer age                                |
| income_lpa    | Income in lakhs per annum (initially text)  |
| browsing_mins | Time spent browsing                         |
| device        | Device used (Mobile/Desktop)                |
| purchase      | Target variable (Yes/No → converted to 1/0) |

---

## ⚙️ Workflow

### 1. Data Cleaning

* Removed extra spaces and inconsistent casing
* Converted `income_lpa` to numeric
* Replaced blank values with NaN
* Imputed missing values:

  * Median for numeric
  * Mode for categorical
* Encoded target variable (Yes = 1, No = 0)

---

### 2. Feature Engineering

* One-hot encoding applied to `device` column (`drop_first=True`)

---

### 3. Train-Test Split

* 80/20 split
* Stratified sampling used
* `random_state = 42` for reproducibility

---

### 4. Feature Scaling

* StandardScaler applied
* Fitted on training data only (avoids data leakage)

---

### 5. Model Training

* Logistic Regression model used
* `random_state = 42`

---

### 6. Predictions

* Predicted class labels (0/1)
* Predicted probabilities using `predict_proba()`

---

### 7. Evaluation

* Train Accuracy
* Test Accuracy
* Identification of borderline predictions:

  * Condition: `0.40 < P(Purchase=1) < 0.60`
  * These cases are flagged for human review

---

## 📊 Sample Output

```
Sample 1 → Predicted: 1, P(Purchase=1): 0.60
Sample 2 → Predicted: 1, P(Purchase=1): 0.64

Train Accuracy: 0.75
Test Accuracy: 0.66

Borderline Predictions:
No borderline cases found.
```

---

## 🚀 How to Run

1. Open project in VS Code
2. Ensure Python is installed
3. Install required libraries:

   ```
   pip install pandas numpy scikit-learn
   ```
4. Run the script:

   ```
   python Regression_classification.py
   ```

---

## 💡 Key Learnings

* Real-world data is often messy and requires preprocessing
* Data cleaning directly impacts model performance
* Logistic Regression provides both predictions and probabilities
* Borderline predictions are critical in real-world decision systems

---

## 📌 Conclusion

This project demonstrates a complete machine learning pipeline — from raw data cleaning to model evaluation — with a focus on realistic data challenges and responsible prediction handling.

---
