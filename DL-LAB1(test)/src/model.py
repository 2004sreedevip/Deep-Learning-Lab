"""Model creation for the notebook experiments."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier

def create_model(model_name, random_state=42):
    models = {
        "decision_tree": DecisionTreeClassifier(random_state=random_state),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(),
        "linear_regression": LinearRegression(),
    }
    key = model_name.lower()
    if key not in models:
        raise ValueError(f"Unsupported model: {model_name}")
    return models[key]
