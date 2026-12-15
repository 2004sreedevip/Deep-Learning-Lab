"""Classification and regression evaluation."""
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
)

def evaluate_classification(y_true, y_pred):
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
    for name, value in results.items():
        print(f"{name.replace('_', ' ').title()}:")
        print(value)
    return results

def evaluate_regression(y_true, y_pred):
    results = {
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2_score": r2_score(y_true, y_pred),
    }
    for name, value in results.items():
        print(f"{name.upper()}: {value}")
    return results
