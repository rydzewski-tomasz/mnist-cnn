"""Find out how long to train the final network, using the validation set only.

The final network combines the best settings from both filter studies: 32 + 64 filters of size 5x5.

Usage:
    uv run python scripts/choose_epochs.py
"""

import json
import statistics
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from mnist_cnn.model import DigitCNN
from mnist_cnn.study import BATCH_SIZE, LEARNING_RATE, split_train_set
from mnist_cnn.train import fit

SEEDS = [0, 1, 2]
EPOCHS = 15
RESULTS_PATH = Path("outputs/epochs.json")
FINAL_NETWORK = {"first_filters": 32, "second_filters": 64, "first_size": 5, "second_size": 5}


def main() -> None:
    train_set, validation_set = split_train_set()
    validation_loader = DataLoader(validation_set, batch_size=1000)

    results = []
    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        torch.manual_seed(seed)
        model = DigitCNN(**FINAL_NETWORK)
        train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        history = fit(
            model, train_loader, validation_loader, nn.CrossEntropyLoss(), optimizer, EPOCHS
        )
        batches = len(train_loader)
        epoch_losses = [
            statistics.mean(history.batch_losses[i * batches : (i + 1) * batches])
            for i in range(EPOCHS)
        ]
        results.append(
            {"seed": seed, "accuracies": history.accuracies[1:], "training_losses": epoch_losses}
        )
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(results, indent=2))

    print("\nepoch  mean training loss  mean validation accuracy  every run")
    for epoch in range(EPOCHS):
        loss = statistics.mean(r["training_losses"][epoch] for r in results)
        accuracies = [r["accuracies"][epoch] for r in results]
        runs = ", ".join(f"{a:.2%}" for a in accuracies)
        print(f"{epoch + 1:5d}  {loss:18.4f}  {statistics.mean(accuracies):24.2%}  {runs}")
    print(f"saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
