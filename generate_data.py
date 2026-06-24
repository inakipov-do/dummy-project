import argparse

import numpy as np
import yaml
from clearml import Task
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def generate_datasets(cfg: dict):
    d = cfg["data"]
    X, y = make_classification(
        n_samples=d["n_samples"],
        n_features=d["n_features"],
        n_classes=d["n_classes"],
        n_informative=d["n_informative"],
        n_redundant=d["n_redundant"],
        random_state=d["random_seed"],
    )

    # First split: hold out test set
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=d["test_split"], random_state=d["random_seed"]
    )

    # Second split: carve val from the remaining train+val
    val_fraction = d["val_split"] / (1.0 - d["test_split"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction, random_state=d["random_seed"]
    )

    return X_train, y_train, X_val, y_val, X_test, y_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    task = Task.init(
        project_name=cfg["clearml"]["project_name"],
        task_name=cfg["clearml"]["generate_task_name"],
    )
    cfg["data"] = task.connect(cfg["data"], name="data")

    X_train, y_train, X_val, y_val, X_test, y_test = generate_datasets(cfg)

    print(
        f"Splits — train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}"
    )

    task.upload_artifact("train_data", artifact_object={"X": X_train, "y": y_train})
    task.upload_artifact("val_data", artifact_object={"X": X_val, "y": y_val})
    task.upload_artifact("test_data", artifact_object={"X": X_test, "y": y_test})

    print(f"Task ID: {task.id}")
    task.close()


if __name__ == "__main__":
    main()
