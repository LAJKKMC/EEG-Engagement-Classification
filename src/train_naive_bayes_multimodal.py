import os
import sys
import json
import pandas as pd

from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from src.dataset import load_selected_subjects
from src.models.naive_bayes import NaiveBayesModel
from src.evaluate import evaluate_classification, print_metrics


BASE_PATH = os.path.join(
    ROOT_DIR,
    "data",
    "regulation-of-brain-cognitive-states-through-auditory-gustatory-and-olfactory-stimulation-with-wearable-monitoring-1.0.0",
    "Experiment_1",
)


def main():
    train_subjects = [f"A{i}" for i in range(1, 9)]
    test_subjects = ["A9", "A10"]

    print("Loading multimodal training subjects...")
    X_train, y_train = load_selected_subjects(
        BASE_PATH,
        train_subjects,
        window_size=2.5,
        use_wearable=True,
    )

    print("\nLoading multimodal testing subjects...")
    X_test, y_test = load_selected_subjects(
        BASE_PATH,
        test_subjects,
        window_size=2.5,
        use_wearable=True,
    )

    print("\nTrain shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    print("\nTrain class distribution:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nTest class distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = NaiveBayesModel()

    print("\nTraining Gaussian Naive Bayes with multimodal features...")
    model.train(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = evaluate_classification(y_test, y_pred)
    print_metrics("Naive Bayes Multimodal Cross-Subject", metrics)

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    metrics_path = os.path.join(
        results_dir,
        "naive_bayes_multimodal_cross_subject_metrics.json",
    )

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nSaved results:")
    print(metrics_path)


if __name__ == "__main__":
    main()