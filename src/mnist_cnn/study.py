"""Comparing variants of the network: many training runs, saved results and a summary."""

import json
import statistics
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split

from mnist_cnn.data import get_datasets
from mnist_cnn.train import fit

SPLIT_SEED = 0
SEEDS = range(10)
BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 0.001
VALIDATION_SIZE = 10_000

Variants = dict[str, Callable[[], nn.Module]]  # name -> function that creates the network


def split_train_set() -> tuple[Subset, Subset]:
    """Split the training set into 50,000 images for training and 10,000 for validation."""
    full_train_set, _ = get_datasets()
    return random_split(
        full_train_set,
        [len(full_train_set) - VALIDATION_SIZE, VALIDATION_SIZE],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )


@torch.no_grad()
def count_dead_filters(model: nn.Module, images: torch.Tensor) -> list[int]:
    """For every ReLU in the network, count filters that do not respond to any of the images."""
    dead = []

    def count(module: nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        strongest = output.transpose(0, 1).flatten(start_dim=1).amax(dim=1)  # one per filter
        dead.append((strongest == 0).sum().item())

    # A forward hook is a function that PyTorch calls after a layer has computed its output.
    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, nn.ReLU)]
    model(images)
    for hook in hooks:
        hook.remove()
    return dead


def run_study(variants: Variants, results_path: Path) -> None:
    """Train every variant once per seed and save the results after every run.

    Runs that are already in the results file are skipped, so a study can be interrupted
    and continued. Delete the file to start over.
    """
    train_set, validation_set = split_train_set()
    validation_loader = DataLoader(validation_set, batch_size=1000)
    validation_images = torch.cat([images for images, _ in validation_loader])

    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(r["variant"], r["seed"]) for r in results}
    results_path.parent.mkdir(parents=True, exist_ok=True)

    for name, create_model in variants.items():
        for seed in SEEDS:
            if (name, seed) in done:
                continue
            print(f"\n=== {name}, seed {seed} ===")
            torch.manual_seed(seed)
            model = create_model()
            train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            history = fit(
                model, train_loader, validation_loader, nn.CrossEntropyLoss(), optimizer, EPOCHS
            )
            first_dead, second_dead = (count_dead_filters(model, validation_images) + [0])[:2]
            results.append(
                {
                    "variant": name,
                    "seed": seed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "accuracy": history.accuracies[-1],
                    "first_dead": first_dead,
                    "second_dead": second_dead,
                }
            )
            results_path.write_text(json.dumps(results, indent=2))

    print_summary(variants, results)
    print(f"saved: {results_path}")


def print_summary(variants: Variants, results: list[dict]) -> None:
    """Print one line per variant: accuracy over all runs and the mean number of dead filters."""
    print("\nvariant      parameters  runs    mean  spread  (min - max)        mean dead filters")
    for name in variants:
        runs = [r for r in results if r["variant"] == name]
        accuracies = [r["accuracy"] for r in runs]
        first_dead = statistics.mean(r["first_dead"] for r in runs)
        second_dead = statistics.mean(r["second_dead"] for r in runs)
        print(
            f"{name:11s}  {runs[0]['parameters']:10,}  {len(runs):4d}  "
            f"{statistics.mean(accuracies):.2%}  {statistics.stdev(accuracies):6.2%}  "
            f"({min(accuracies):.2%} - {max(accuracies):.2%})  {first_dead:.1f} + {second_dead:.1f}"
        )
