import argparse

import numpy as np
import torch
import torch.nn as nn
import yaml
from clearml import Task
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange


class MLPModel(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_data_artifacts(task_id: str | None, task_name: str, project_name: str):
    if task_id:
        data_task = Task.get_task(task_id=task_id)
    else:
        data_task = Task.get_task(project_name=project_name, task_name=task_name)

    X_train = data_task.artifacts["train_data"].get()["X"]
    y_train = data_task.artifacts["train_data"].get()["y"]
    X_val = data_task.artifacts["val_data"].get()["X"]
    y_val = data_task.artifacts["val_data"].get()["y"]
    X_test = data_task.artifacts["test_data"].get()["X"]
    y_test = data_task.artifacts["test_data"].get()["y"]

    return X_train, y_train, X_val, y_val, X_test, y_test


def make_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
):
    def to_tensors(X, y):
        return TensorDataset(
            torch.from_numpy(X).float(),
            torch.from_numpy(y).long(),
        )

    train_loader = DataLoader(to_tensors(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(to_tensors(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(to_tensors(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def train_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_accuracy(model, loader) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            preds = model(X_batch).argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-task-id", default=None, help="ClearML task ID from generate_data.py")
    args = parser.parse_args()

    cfg = load_config(args.config)

    task = Task.init(
        project_name=cfg["clearml"]["project_name"],
        task_name=cfg["clearml"]["train_task_name"],
    )

    cfg["data"] = task.connect(cfg["data"], name="data")
    cfg["model"] = task.connect(cfg["model"], name="model")

    seed = cfg["data"]["random_seed"]
    task.add_tags([f"seed={seed}"])
    set_seed(seed)

    print("Fetching data artifacts from ClearML...")
    X_train, y_train, X_val, y_val, X_test, y_test = get_data_artifacts(
        task_id=args.data_task_id,
        task_name=cfg["clearml"]["generate_task_name"],
        project_name=cfg["clearml"]["project_name"],
    )
    print(f"Loaded — train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}")

    train_loader, val_loader, test_loader = make_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test,
        batch_size=cfg["model"]["batch_size"],
    )

    model = MLPModel(
        n_features=cfg["data"]["n_features"],
        hidden_size=cfg["model"]["hidden_size"],
        n_classes=cfg["data"]["n_classes"],
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["model"]["learning_rate"],
        weight_decay=cfg["model"]["weight_decay"],
    )

    logger = task.get_logger()
    logger.report_single_value("seed", seed)
    n_epochs = cfg["model"]["n_epochs"]

    for epoch in trange(1, n_epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        val_acc = evaluate_accuracy(model, val_loader)

        logger.report_scalar("Loss", "train", value=train_loss, iteration=epoch)
        logger.report_scalar("Accuracy", "validation", value=val_acc, iteration=epoch)

        print(f"Epoch {epoch:3d}/{n_epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f}")

    test_acc = evaluate_accuracy(model, test_loader)
    logger.report_scalar("Accuracy", "test", value=test_acc, iteration=n_epochs)
    logger.report_single_value("test_accuracy", test_acc)
    print(f"Test accuracy: {test_acc:.4f}")

    model_path = "model.pt"
    torch.save(model.state_dict(), model_path)
    task.upload_artifact("trained_model", artifact_object=model_path)
    print(f"Model saved and uploaded to ClearML.")

    task.close()


if __name__ == "__main__":
    main()
