"""Run all machine-learning experiments."""
from src.train import run_classification_experiment, run_regression_experiment

def main():
    run_classification_experiment("iris", "decision_tree")
    run_classification_experiment("breast_cancer", "logistic_regression")
    run_classification_experiment("wine", "knn")
    run_regression_experiment("diabetes")

if __name__ == "__main__":
    main()
