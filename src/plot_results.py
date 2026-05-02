import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(FIG_DIR, exist_ok=True)


FINAL_FILES = [
    ("Decision Tree", "EEG", "decision_tree_cross_subject_metrics.json"),
    ("Decision Tree", "EEG+Wearable", "decision_tree_multimodal_cross_subject_metrics.json"),
    ("MLP", "EEG", "mlp_v1_eeg_cross_subject_metrics.json"),
    ("MLP", "EEG+Wearable", "mlp_v1_multimodal_cross_subject_metrics.json"),
    ("Naive Bayes", "EEG", "naive_bayes_cross_subject_metrics.json"),
    ("Naive Bayes", "EEG+Wearable", "naive_bayes_multimodal_cross_subject_metrics.json"),
]


def load_results():
    rows = []

    for model, modality, filename in FINAL_FILES:
        path = os.path.join(RESULTS_DIR, filename)

        with open(path, "r") as f:
            data = json.load(f)

        rows.append({
            "Model": model,
            "Modality": modality,
            "Accuracy": data["accuracy"],
            "Precision": data["precision"],
            "Recall": data["recall"],
            "F1": data["f1"],
            "Confusion Matrix": data["confusion_matrix"],
        })

    return pd.DataFrame(rows)


def plot_bar(df, metric):
    df_plot = df.pivot(index="Model", columns="Modality", values=metric)

    ax = df_plot.plot(kind="bar", figsize=(8, 5))
    ax.set_title(f"{metric} Comparison")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Model")
    ax.legend(title="Modality")
    plt.xticks(rotation=0)
    plt.tight_layout()

    output_path = os.path.join(FIG_DIR, f"{metric.lower()}_comparison.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Saved:", output_path)


def plot_confusion_matrices(df):
    for _, row in df.iterrows():
        cm = np.array(row["Confusion Matrix"])

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Low", "High"],
        )

        disp.plot(values_format="d")
        plt.title(f"{row['Model']} ({row['Modality']})")

        filename = (
            f"confusion_matrix_"
            f"{row['Model'].lower().replace(' ', '_')}_"
            f"{row['Modality'].lower().replace('+', '_').replace(' ', '_')}.png"
        )

        output_path = os.path.join(FIG_DIR, filename)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()

        print("Saved:", output_path)


def main():
    df = load_results()

    summary_path = os.path.join(RESULTS_DIR, "final_results_summary.csv")
    df.drop(columns=["Confusion Matrix"]).to_csv(summary_path, index=False)

    print("Saved summary:", summary_path)

    plot_bar(df, "Accuracy")
    plot_bar(df, "F1")
    plot_bar(df, "Precision")
    plot_bar(df, "Recall")

    plot_confusion_matrices(df)


if __name__ == "__main__":
    main()