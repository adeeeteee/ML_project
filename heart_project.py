import pandas as pd

#1. Load dataset and data collection 
df = pd.read_csv('heart.csv')
print("Dataset Preview:\n")
print(df.head().to_string())

# Split data
X = df.drop('target', axis=1)
y = df['target']

#2. train_test_split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nData split done!")

# Import models
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

# ================================
# TRAIN MODELS
# ================================

# Decision Tree
dt = DecisionTreeClassifier(max_depth=5)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# ================================
# ACCURACY (SEPARATE OUTPUT)
# ================================

acc_dt = accuracy_score(y_test, y_pred_dt)
acc_rf = accuracy_score(y_test, y_pred_rf)
acc_lr = accuracy_score(y_test, y_pred_lr)

print("\n=== ACCURACY RESULTS ===\n")
print(f"Decision Tree Accuracy: {acc_dt:.4f} ({acc_dt*100:.2f}%)")
print(f"Random Forest Accuracy: {acc_rf:.4f} ({acc_rf*100:.2f}%)")
print(f"Logistic Regression Accuracy: {acc_lr:.4f} ({acc_lr*100:.2f}%)")

# ================================
# CREATE METRICS TABLE (FIXED)
# ================================

models = ["Decision Tree", "Random Forest", "Logistic Regression"]
y_preds = [y_pred_dt, y_pred_rf, y_pred_lr]

data = []

for name, y_pred in zip(models, y_preds):
    data.append([
        name,
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred),
        recall_score(y_test, y_pred),
        f1_score(y_test, y_pred),
        roc_auc_score(y_test, y_pred),
        len(y_test)
    ])

results = pd.DataFrame(data, columns=[
    "Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "Support"
])

# ================================
# DISPLAY BOX TABLE
# ================================

from tabulate import tabulate

print("\n\n=== FINAL METRICS TABLE ===\n")
print(tabulate(results, headers='keys', tablefmt='grid', showindex=False))

# ================================
# CONFUSION MATRICES
# ================================

print("\n\n=== CONFUSION MATRICES ===\n")

print("Decision Tree:\n", confusion_matrix(y_test, y_pred_dt))
print("\nRandom Forest:\n", confusion_matrix(y_test, y_pred_rf))
print("\nLogistic Regression:\n", confusion_matrix(y_test, y_pred_lr))

# ================================
# FINAL PREDICTION
# ================================

print("\n\n=== FINAL PREDICTION FOR THE PATIENT ===\n")

# Create DataFrame with SAME column names
new_patient = pd.DataFrame(
    [[52, 1, 0, 125, 212, 0, 1, 168, 0, 1.0, 2, 2, 3]],
    columns=X.columns
)

# Predict using Random Forest
prediction = rf.predict(new_patient)

# Output result
if prediction[0] == 1:
    print("The person HAS Heart Disease :( ")
else:
    print("The person does NOT have Heart Disease :) ")


# ================================
# ROC CURVE (ALL 3 MODELS)
# ================================

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# Get probabilities
y_prob_dt = dt.predict_proba(X_test)[:, 1]
y_prob_rf = rf.predict_proba(X_test)[:, 1]
y_prob_lr = lr.predict_proba(X_test)[:, 1]

# Compute ROC curves
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)

# Compute AUC scores
auc_dt = auc(fpr_dt, tpr_dt)
auc_rf = auc(fpr_rf, tpr_rf)
auc_lr = auc(fpr_lr, tpr_lr)

# Plot all curves
plt.figure(figsize=(8,6))

plt.plot(fpr_dt, tpr_dt, color='blue', label=f'Decision Tree (AUC = {auc_dt:.2f})')
plt.plot(fpr_rf, tpr_rf, color='green', label=f'Random Forest (AUC = {auc_rf:.2f})')
plt.plot(fpr_lr, tpr_lr, color='orange', label=f'Logistic Regression (AUC = {auc_lr:.2f})')

# Diagonal line (random guess)
plt.plot([0, 1], [0, 1], color='red', linestyle='--')

# Labels and title
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison (All Models)')

plt.legend()
plt.grid()
plt.show()


