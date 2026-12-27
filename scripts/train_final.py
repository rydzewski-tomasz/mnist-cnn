"""Train the final network on all 60,000 training images and measure it once on the test set.

The settings come from experiments on the validation set: the number and size of filters from the
filter studies, the number of epochs from choose_epochs.py. The test set is used only here, at the
very end, so that the result is an honest estimate for digits the network has never seen.

Usage:
    uv run python scripts/train_final.py
"""

from pathlib import Path

import torch
from choose_epochs import FINAL_NETWORK
from torch import nn
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.study import BATCH_SIZE, LEARNING_RATE
from mnist_cnn.train import evaluate, train_one_epoch

SEED = 0
EPOCHS = 8
MODEL_PATH = Path("outputs/final_model.pt")


def main() -> None:
    torch.manual_seed(SEED)
    train_set, test_set = get_datasets()
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)

    model = DigitCNN(**FINAL_NETWORK)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")
        losses = train_one_epoch(model, train_loader, loss_fn, optimizer)
        print(f"  average loss {sum(losses) / len(losses):.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)

    accuracy = evaluate(model, DataLoader(test_set, batch_size=1000))
    mistakes = round((1 - accuracy) * len(test_set))
    print(f"\nTest accuracy: {accuracy:.2%} ({mistakes} mistakes in {len(test_set):,} images)")
    print(f"saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
