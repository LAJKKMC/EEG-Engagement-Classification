import os
import sys
import json
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from src.dataset import load_selected_subjects
from src.models.decision_tree import DecisionTreeModel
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

    model = DecisionTreeModel(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
    )

    print("\nTraining Decision Tree with multimodal cross-subject split...")
    model.train(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = evaluate_classification(y_test, y_pred)
    print_metrics("Decision Tree Multimodal Cross-Subject", metrics)

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    metrics_path = os.path.join(
        results_dir,
        "decision_tree_multimodal_cross_subject_metrics.json",
    )

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    stats = ["mean", "std", "min", "max", "median", "energy"]
    channels = ["TP9", "AF7", "AF8", "TP10"]

    feature_names = [
        f"{channel}_{stat}"
        for stat in stats
        for channel in channels
    ]

    feature_names += [
        "HR_mean",
        "HR_std",
        "EDA_mean",
        "EDA_std",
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
        "decision_tree_multimodal_cross_subject_feature_importance.csv",
    )

    importance_df.to_csv(importance_path, index=False)

    print("\nSaved results:")
    print(metrics_path)
    print(importance_path)

    print("\nFeature importance:")
    print(importance_df)


if __name__ == "__main__":
    main()