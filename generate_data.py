import argparse
import os
import tempfile

import numpy as np
import yaml
from clearml import Dataset, Task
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

    return X, y, X_train, y_train, X_val, y_val, X_test, y_test


def _create_and_finalize(name: str, project: str, arrays: dict, tags: list, parent_id: str = None) -> str:
    dataset = Dataset.create(
        dataset_name=name,
        dataset_project=project,
        parent_datasets=[parent_id] if parent_id else None,
    )
    dataset.tags = tags
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, f"{name}.npz")
        np.savez(path, **arrays)
        dataset.add_files(path)
        dataset.upload()
    dataset.finalize()
    return dataset.id


def register_dataset(cfg: dict, task: Task, X: np.ndarray, y: np.ndarray, splits: dict) -> str:
    base_name = cfg["clearml"]["dataset_name"]
    project = cfg["clearml"]["project_name"]
    seed_tag = f"seed={cfg['data']['random_seed']}"

    parent_id = _create_and_finalize(base_name, project, {"X": X, "y": y}, [seed_tag])

    for split_name, arrays in splits.items():
        _create_and_finalize(
            f"{base_name}_{split_name}", project, arrays, [seed_tag, f"split={split_name}"], parent_id
        )

    task.add_tags([f"dataset_id={parent_id}"])
    return parent_id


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

    X, y, X_train, y_train, X_val, y_val, X_test, y_test = generate_datasets(cfg)

    print(
        f"Splits — train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}"
    )

    task.upload_artifact("train_data", artifact_object={"X": X_train, "y": y_train})
    task.upload_artifact("val_data", artifact_object={"X": X_val, "y": y_val})
    task.upload_artifact("test_data", artifact_object={"X": X_test, "y": y_test})

    splits = {
        "train": {"X": X_train, "y": y_train},
        "val": {"X": X_val, "y": y_val},
        "test": {"X": X_test, "y": y_test},
    }
    dataset_id = register_dataset(cfg, task, X, y, splits)
    print(f"Dataset ID: {dataset_id}")

    print(f"Task ID: {task.id}")
    task.close()


if __name__ == "__main__":
    main()
