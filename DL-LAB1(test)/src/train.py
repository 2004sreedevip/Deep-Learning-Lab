"""Training and experiment orchestration."""
from sklearn.model_selection import cross_val_score
from .data import load_dataset, split_data
from .model import create_model
from .evaluate import evaluate_classification, evaluate_regression

def run_classification_experiment(dataset_name, model_name, random_state=42,
                                  test_size=0.2, cv=5):
    x, y, _ = load_dataset(dataset_name)
    x_train, x_test, y_train, y_test = split_data(
        x, y, test_size=test_size, random_state=random_state
    )
    model = create_model(model_name, random_state)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"\n=== {dataset_name}: {model_name} ===")
    metrics = evaluate_classification(y_test, predictions)
    scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")
    print("Cross-validation scores:", scores)
    print("Mean CV Accuracy:", scores.mean())
    return {"model": model, "predictions": predictions, "metrics": metrics,
            "cv_scores": scores}

def run_regression_experiment(dataset_name="diabetes", random_state=42,
                              test_size=0.2):
    x, y, _ = load_dataset(dataset_name)
    x_train, x_test, y_train, y_test = split_data(
        x, y, test_size=test_size, random_state=random_state
    )
    model = create_model("linear_regression", random_state)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"\n=== {dataset_name}: Linear Regression ===")
    metrics = evaluate_regression(y_test, predictions)
    return {"model": model, "predictions": predictions, "metrics": metrics}
