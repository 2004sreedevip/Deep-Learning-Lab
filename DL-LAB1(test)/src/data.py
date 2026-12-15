"""Dataset loading and splitting."""
from sklearn.datasets import load_iris, load_breast_cancer, load_wine, load_diabetes
from sklearn.model_selection import train_test_split

def load_dataset(name):
    loaders = {
        "iris": load_iris,
        "breast_cancer": load_breast_cancer,
        "wine": load_wine,
        "diabetes": load_diabetes,
    }
    key = name.lower()
    if key not in loaders:
        raise ValueError(f"Unsupported dataset: {name}")
    dataset = loaders[key]()
    return dataset.data, dataset.target, dataset

def split_data(x, y, test_size=0.2, random_state=42):
    return train_test_split(x, y, test_size=test_size, random_state=random_state)
