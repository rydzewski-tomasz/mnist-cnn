"""Train the same network with Adam and with plain SGD, then compare the results.

Accuracy is measured on 10,000 images held out from the training set (a validation set),
so the test set stays untouched while we choose between settings.

Usage:
    uv run python scripts/compare_optimizers.py
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.plots import save_loss_comparison
from mnist_cnn.train import fit

SEED = 0
BATCH_SIZE = 64
EPOCHS = 3
VALIDATION_SIZE = 10_000
PLOT_PATH = Path("outputs/optimizers.png")

# name -> (optimizer class, learning rate, line color)
RUNS = {
    "Adam, lr 0.001": (torch.optim.Adam, 0.001, "#257de0"),
    "SGD, lr 0.001": (torch.optim.SGD, 0.001, "#f5b48a"),
    "SGD, lr 0.01": (torch.optim.SGD, 0.01, "#e8752e"),
    "SGD, lr 0.1": (torch.optim.SGD, 0.1, "#8f3d0c"),
}


def main() -> None:
    full_train_set, _ = get_datasets()
    train_set, validation_set = random_split(
        full_train_set,
        [len(full_train_set) - VALIDATION_SIZE, VALIDATION_SIZE],
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(validation_set, batch_size=1000)

    histories = {}
    for name, (optimizer_class, learning_rate, _) in RUNS.items():
        print(f"\n=== {name} ===")
        torch.manual_seed(SEED)  # same initial weights and batches for every run
        model = DigitCNN()
        train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
        optimizer = optimizer_class(model.parameters(), lr=learning_rate)
        histories[name] = fit(
            model, train_loader, validation_loader, nn.CrossEntropyLoss(), optimizer, EPOCHS
        )

    print("\nValidation accuracy after each epoch:")
    for name, history in histories.items():
        print(f"  {name:15s}", "  ".join(f"{a:.2%}" for a in history.accuracies[1:]))

    save_loss_comparison(
        {name: history.batch_losses for name, history in histories.items()},
        {name: color for name, (_, _, color) in RUNS.items()},
        PLOT_PATH,
    )
    print(f"saved: {PLOT_PATH}")


if __name__ == "__main__":
    main()
