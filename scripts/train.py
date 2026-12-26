"""Train the digit classifier, report its test accuracy and plot the training curves."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.plots import save_training_curves
from mnist_cnn.train import fit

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

    history = fit(model, train_loader, test_loader, loss_fn, optimizer, EPOCHS)

    save_training_curves(history.batch_losses, history.accuracies, CURVES_PATH)
    torch.save(model.state_dict(), MODEL_PATH)  # only the weights, not the code
    print(f"saved: {CURVES_PATH}, {MODEL_PATH}")


if __name__ == "__main__":
    main()
