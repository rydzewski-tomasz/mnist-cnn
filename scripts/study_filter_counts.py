"""Train networks with different numbers of filters and compare them.

Only one layer changes at a time, except for the largest network, where both are doubled.
Every variant is trained several times from different random weights, because a single run cannot
tell a better network from a lucky start.
Accuracy is measured on 10,000 validation images held out from the training set.

Results are saved after every run, and runs that are already in the results file are skipped,
so the study can be interrupted and continued. Delete the file to start over.

Usage:
    uv run python scripts/study_filter_counts.py
"""

import json
import statistics
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.train import fit

SPLIT_SEED = 0
SEEDS = range(10)
BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 0.001
VALIDATION_SIZE = 10_000
RESULTS_PATH = Path("outputs/filter_counts.json")

# (filters in the first layer, filters in the second layer)
VARIANTS = [(4, 32), (8, 32), (16, 32), (32, 32), (16, 8), (16, 16), (16, 64), (32, 64)]


@torch.no_grad()
def count_dead_filters(model: DigitCNN, images: torch.Tensor) -> tuple[int, int]:
    """Count filters of both layers that do not respond to any of the images."""
    first_maps = model.layers[:2](images)
    second_maps = model.layers[2:5](first_maps)
    first_dead = (first_maps.amax(dim=(0, 2, 3)) == 0).sum().item()
    second_dead = (second_maps.amax(dim=(0, 2, 3)) == 0).sum().item()
    return first_dead, second_dead


def main() -> None:
    full_train_set, _ = get_datasets()
    train_set, validation_set = random_split(
        full_train_set,
        [len(full_train_set) - VALIDATION_SIZE, VALIDATION_SIZE],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    validation_loader = DataLoader(validation_set, batch_size=1000)
    validation_images = torch.cat([images for images, _ in validation_loader])

    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else []
    done = {(r["first_filters"], r["second_filters"], r["seed"]) for r in results}
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for first_filters, second_filters in VARIANTS:
        for seed in SEEDS:
            if (first_filters, second_filters, seed) in done:
                continue
            print(f"\n=== {first_filters} + {second_filters} filters, seed {seed} ===")
            torch.manual_seed(seed)
            model = DigitCNN(first_filters, second_filters)
            train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            history = fit(
                model, train_loader, validation_loader, nn.CrossEntropyLoss(), optimizer, EPOCHS
            )
            first_dead, second_dead = count_dead_filters(model, validation_images)
            results.append(
                {
                    "first_filters": first_filters,
                    "second_filters": second_filters,
                    "seed": seed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "accuracy": history.accuracies[-1],
                    "first_dead": first_dead,
                    "second_dead": second_dead,
                }
            )
            RESULTS_PATH.write_text(json.dumps(results, indent=2))

    print("\nfilters  parameters  runs    mean  spread  (min - max)        mean dead filters")
    for first_filters, second_filters in VARIANTS:
        runs = [
            r
            for r in results
            if (r["first_filters"], r["second_filters"]) == (first_filters, second_filters)
        ]
        accuracies = [r["accuracy"] for r in runs]
        first_dead = statistics.mean(r["first_dead"] for r in runs)
        second_dead = statistics.mean(r["second_dead"] for r in runs)
        print(
            f"{first_filters:2d} + {second_filters:2d}  {runs[0]['parameters']:10,}  "
            f"{len(runs):4d}  "
            f"{statistics.mean(accuracies):.2%}  {statistics.stdev(accuracies):6.2%}  "
            f"({min(accuracies):.2%} - {max(accuracies):.2%})  {first_dead:.1f} + {second_dead:.1f}"
        )
    print(f"saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
