import argparse
from pathlib import Path

import numpy as np


BASE_SIZES = (1, 5, 10, 100)
FOLDS = range(1, 11)


def load_prediction(path: Path) -> np.ndarray:
    prediction = np.loadtxt(path, delimiter=",", dtype=int)
    prediction = np.atleast_2d(prediction)
    if prediction.shape[1] != 2:
        raise ValueError(f"{path} must contain exactly two columns")
    return prediction


def evaluate(target_path: Path, experiments_dir: Path) -> None:
    targets = np.loadtxt(target_path)
    sample_count = targets.shape[0]
    allowed_labels = np.unique(targets)

    for base_size in BASE_SIZES:
        fold_accuracies = []
        covered_ids = []

        for fold in FOLDS:
            result_path = experiments_dir / f"base{base_size}_fold{fold}.csv"
            if not result_path.is_file():
                raise FileNotFoundError(f"Missing result file: {result_path}")

            prediction = load_prediction(result_path)
            sample_ids = prediction[:, 0]
            predicted_labels = prediction[:, 1]

            if np.any(sample_ids < 1) or np.any(sample_ids > sample_count):
                raise ValueError(f"Out-of-range sample id in {result_path}")
            if not np.all(np.isin(predicted_labels, allowed_labels)):
                raise ValueError(
                    f"Unexpected label in {result_path}; expected one of "
                    f"{allowed_labels.tolist()}"
                )

            accuracy = np.mean(targets[sample_ids - 1] == predicted_labels)
            fold_accuracies.append(float(accuracy))
            covered_ids.extend(sample_ids.tolist())

        expected_ids = list(range(1, sample_count + 1))
        if sorted(covered_ids) != expected_ids:
            raise ValueError(
                f"Predictions for T={base_size} do not cover every sample exactly once"
            )

        print(
            f"T={base_size:>3}: mean_accuracy={np.mean(fold_accuracies):.4f}, "
            f"folds={len(fold_accuracies)}, samples={len(covered_ids)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify AdaBoost experiment outputs")
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.targets, args.experiments)
