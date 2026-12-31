import pickle
import pandas as pd


def load_package(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(package, values):
    """Kembalikan (nama kelas, probabilitas tiap kelas)."""
    X = pd.DataFrame([values])[package["feature_names"]]
    model, labels = package["model"], package["class_labels"]
    kelas = labels[model.predict(X)[0]]
    proba = pd.Series(
        model.predict_proba(X)[0],
        index=[labels[c] for c in model.classes_],
    )
    return kelas, proba