"""Train the digit classifier, report its test accuracy and plot the training curves."""

import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.plots import save_training_curves
from mnist_cnn.train import evaluate, train_one_epoch

SEED = 0
BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 0.001
CURVES_PATH = Path("outputs/training_curves.png")
MODEL_PATH = Path("outputs/model.pt")


def main() -> None:
    torch.manual_seed(SEED)  # same initial weights and shuffling on every run

    train_set, test_set = get_datasets()
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    model = DigitCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    batch_losses = []
    accuracies = [evaluate(model, test_loader)]
    print(f"Before training: test accuracy {accuracies[0]:.2%}")
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")
        start = time.perf_counter()
        epoch_losses = train_one_epoch(model, train_loader, loss_fn, optimizer)
        seconds = time.perf_counter() - start
        batch_losses += epoch_losses
        accuracies.append(evaluate(model, test_loader))
        average_loss = sum(epoch_losses) / len(epoch_losses)
        print(
            f"  average loss {average_loss:.3f}, "
            f"test accuracy {accuracies[-1]:.2%} ({seconds:.0f} s)"
        )

    save_training_curves(batch_losses, accuracies, CURVES_PATH)
    torch.save(model.state_dict(), MODEL_PATH)  # only the weights, not the code
    print(f"saved: {CURVES_PATH}, {MODEL_PATH}")


if __name__ == "__main__":
    main()
