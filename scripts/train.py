"""Train the digit classifier and report its accuracy on the test set."""

import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.train import evaluate, train_one_epoch

SEED = 0
BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 0.001


def main() -> None:
    torch.manual_seed(SEED)  # same initial weights and shuffling on every run

    train_set, test_set = get_datasets()
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    model = DigitCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Before training: test accuracy {evaluate(model, test_loader):.2%}")
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")
        start = time.perf_counter()
        average_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        seconds = time.perf_counter() - start
        accuracy = evaluate(model, test_loader)
        print(f"  average loss {average_loss:.3f}, test accuracy {accuracy:.2%} ({seconds:.0f} s)")


if __name__ == "__main__":
    main()
