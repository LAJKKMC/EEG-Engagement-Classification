import os
import sys
import json
import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from src.dataset import load_selected_subjects
from src.models.mlp import MLPModel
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

    batch_size = 128
    epochs = 50
    lr = 1e-3

    print("Loading multimodal training subjects...")
    X_train, y_train = load_selected_subjects(
        BASE_PATH,
        train_subjects,
        use_wearable=True,
    )

    print("\nLoading multimodal testing subjects...")
    X_test, y_test = load_selected_subjects(
        BASE_PATH,
        test_subjects,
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

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )

    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = MLPModel(
        input_dim=X_train.shape[1],
        hidden_dim=64,
        dropout=0.3,
        lr=lr,
        weight_decay=1e-4,
    )

    print("\nUsing device:", model.device)
    print("\nTraining MLP v1 multimodal...")

    for epoch in range(1, epochs + 1):
        loss = model.train_one_epoch(train_loader)

        if epoch % 5 == 0 or epoch == 1:
            y_pred_train = model.predict(train_loader)
            train_metrics = evaluate_classification(y_train, y_pred_train)

            print(
                f"Epoch [{epoch:03d}/{epochs}] "
                f"Loss: {loss:.4f} "
                f"Train Acc: {train_metrics['accuracy']:.4f} "
                f"Train F1: {train_metrics['f1']:.4f}"
            )

    print("\nEvaluating on multimodal cross-subject test set...")
    y_pred = model.predict(test_loader)

    metrics = evaluate_classification(y_test, y_pred)
    print_metrics("MLP v1 Multimodal Cross-Subject", metrics)

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    metrics_path = os.path.join(
        results_dir,
        "mlp_v1_multimodal_cross_subject_metrics.json",
    )
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    model_path = os.path.join(
        results_dir,
        "mlp_v1_multimodal_cross_subject.pt",
    )
    model.save(model_path)

    print("\nSaved results:")
    print(metrics_path)
    print(model_path)


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    main()