import os
import sys
import json
import pandas as pd

from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from src.dataset import EEGDataset
from src.models.decision_tree import DecisionTreeModel
from src.evaluate import evaluate_classification, print_metrics


DATA_PATH = os.path.join(
    ROOT_DIR,
    "data",
    "regulation-of-brain-cognitive-states-through-auditory-gustatory-and-olfactory-stimulation-with-wearable-monitoring-1.0.0",
    "Experiment_1",
    "A1",
)


def main():
    print("Loading dataset...")

    from src.dataset import load_multiple_subjects

    BASE_PATH = os.path.join(
        ROOT_DIR,
        "data",
        "regulation-of-brain-cognitive-states-through-auditory-gustatory-and-olfactory-stimulation-with-wearable-monitoring-1.0.0",
        "Experiment_1",
    )

    X, y = load_multiple_subjects(BASE_PATH, subject_prefix="A")

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    if len(X) == 0:
        raise ValueError("No samples extracted. Please check dataset.py.")

    print("Class distribution:")
    print(pd.Series(y).value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = DecisionTreeModel(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
    )

    print("\nTraining Decision Tree...")
    model.train(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = evaluate_classification(y_test, y_pred)
    print_metrics("Decision Tree", metrics)

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    metrics_path = os.path.join(results_dir, "decision_tree_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    stats = ["mean", "std", "min", "max", "median", "energy"]
    channels = ["TP9", "AF7", "AF8", "TP10"]

    feature_names = [
        f"{channel}_{stat}"
        for stat in stats
        for channel in channels
    ]

    importance = model.get_feature_importance()

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
        }
    ).sort_values(by="importance", ascending=False)

    importance_path = os.path.join(
        results_dir,
        "decision_tree_feature_importance.csv",
    )
    importance_df.to_csv(importance_path, index=False)

    print("\nSaved results:")
    print(metrics_path)
    print(importance_path)

    print("\nFeature importance:")
    print(importance_df)


if __name__ == "__main__":
    main()