import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x):
        return self.network(x)


class MLPModel:
    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        dropout=0.3,
        lr=1e-3,
        weight_decay=1e-4,
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = MLPClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    def train_one_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0

        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device).float()
            y_batch = y_batch.to(self.device).long()

            logits = self.model(X_batch)
            loss = self.criterion(logits, y_batch)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * X_batch.size(0)

        return total_loss / len(dataloader.dataset)

    def predict(self, dataloader):
        self.model.eval()
        preds = []

        with torch.no_grad():
            for X_batch, _ in dataloader:
                X_batch = X_batch.to(self.device).float()
                logits = self.model(X_batch)
                pred = torch.argmax(logits, dim=1)
                preds.extend(pred.cpu().numpy())

        return preds

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))