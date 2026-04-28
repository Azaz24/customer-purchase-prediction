# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# =========================
# DATASET
# =========================
data = {
    'age':           [22, 35, 28, 45, 52, 31, 40, 26, 60, 33, 48, 55, 29, 37, 41],
    'income_lpa':    ['4.5', '12.0', '6.8', ' ', '18.5', '9.2', '14.0',
                      '5.1', '22.0', '7.4', '16.3', '11.0', '5.9', '8.7', '13.5'],
    'browsing_mins': [15, 42, 8, 55, 30, 22, 47, 10, 60, 18, 38, 25, 12, 44, 33],
    'device':        ['Mobile', 'Desktop', 'Mobile', 'Desktop', 'Desktop',
                      'Mobile', 'Desktop', 'Mobile', 'Desktop', 'Mobile',
                      'Desktop', 'Mobile', 'Mobile', 'Desktop', 'Desktop'],
    'purchase':      ['Yes ', ' No', 'yes', 'NO', 'Yes', 'no', 'YES', ' ',
                      'Yes', 'No', 'yes', 'No', 'YES', ' No', 'Yes']
}

df = pd.DataFrame(data)

print("\nOriginal Data:\n", df)


# =========================
# TASK 1 — DATA CLEANING
# =========================

# Clean purchase column
df['purchase'] = df['purchase'].str.strip().str.lower()

# Replace blank strings with NaN
df.replace('', np.nan, inplace=True)
df.replace(' ', np.nan, inplace=True)

# Convert income_lpa to numeric
df['income_lpa'] = pd.to_numeric(df['income_lpa'], errors='coerce')

# Fill missing values
# Numeric → median
df['income_lpa'] = df['income_lpa'].fillna(df['income_lpa'].median())

# Categorical → mode
df['purchase'] = df['purchase'].fillna(df['purchase'].mode()[0])

# Encode purchase (Yes=1, No=0)
df['purchase'] = df['purchase'].map({'yes': 1, 'no': 0})

print("\nCleaned Data:\n", df)


# =========================
# TASK 2 — ENCODE, SPLIT, SCALE
# =========================

# One-hot encoding (drop_first=True)
df = pd.get_dummies(df, columns=['device'], drop_first=True)

# Split features & target
X = df.drop('purchase', axis=1)
y = df['purchase']

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =========================
# TASK 3 — TRAIN & PREDICT
# =========================

model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Probabilities
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\nPredictions with Probabilities:")
for i in range(len(y_pred)):
    print(f"Sample {i+1} → Predicted: {y_pred[i]}, P(Purchase=1): {y_prob[i]:.2f}")


# =========================
# TASK 4 — EVALUATION
# =========================

# Accuracy
train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
test_acc = accuracy_score(y_test, y_pred)

print("\nTrain Accuracy:", train_acc)
print("Test Accuracy:", test_acc)

# Borderline predictions (0.40 < prob < 0.60)
print("\nBorderline Predictions (0.40 < P < 0.60):")

found = False
for i, prob in enumerate(y_prob):
    if 0.40 < round(prob, 2) < 0.60:
        print(f"Sample {i+1} → Probability: {prob:.2f}")
        found = True

if not found:
    print("No borderline cases found.")