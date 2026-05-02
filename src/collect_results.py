import os
import json
import pandas as pd


RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results",
)

FILES = [
    ("Decision Tree", "EEG", "decision_tree_cross_subject_metrics.json"),
    ("Decision Tree", "EEG+Wearable", "decision_tree_multimodal_cross_subject_metrics.json"),

    ("MLP", "EEG", "mlp_v1_eeg_cross_subject_metrics.json"),
    ("MLP", "EEG+Wearable", "mlp_v1_multimodal_cross_subject_metrics.json"),

    ("Naive Bayes", "EEG", "naive_bayes_cross_subject_metrics.json"),
    ("Naive Bayes", "EEG+Wearable", "naive_bayes_multimodal_cross_subject_metrics.json"),
]


def load_metrics(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)

    return {
        "Accuracy": data["accuracy"],
        "Precision": data["precision"],
        "Recall": data["recall"],
        "F1": data["f1"],
    }


def main():
    rows = []

    for model, modality, filename in FILES:
        file_path = os.path.join(RESULTS_DIR, filename)

        if not os.path.exists(file_path):
            print(f"[Warning] Missing: {filename}")
            continue

        metrics = load_metrics(file_path)

        row = {
            "Model": model,
            "Modality": modality,
            **metrics,
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    df = df.sort_values(by=["Model", "Modality"])

    print("\nFinal Results:")
    print(df)

    output_path = os.path.join(RESULTS_DIR, "final_results_summary.csv")
    df.to_csv(output_path, index=False)

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()