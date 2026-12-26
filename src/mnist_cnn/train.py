"""Training and evaluation loops."""

import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

LOG_EVERY = 200  # batches


@dataclass
class History:
    """What happened during training."""

    batch_losses: list[float]  # loss of every batch
    accuracies: list[float]  # accuracy before training, then after every epoch


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> list[float]:
    """Go through the training set once, updating the weights after every batch.

    Returns the loss of every batch, in order.
    """
    model.train()
    batch_losses = []
    for batch_number, (images, labels) in enumerate(loader, start=1):
        logits = model(images)  # forward pass: images -> 10 scores per image
        loss = loss_fn(logits, labels)  # one number: how wrong the batch was

        optimizer.zero_grad()  # clear gradients left over from the previous batch
        loss.backward()  # backward pass: compute a gradient for every weight
        optimizer.step()  # update all weights using their gradients

        batch_losses.append(loss.item())
        if batch_number == 1 or batch_number % LOG_EVERY == 0:
            print(f"  batch {batch_number:4d}/{len(loader)}  loss {loss.item():.3f}")
    return batch_losses


@torch.no_grad()  # no learning here, so PyTorch can skip tracking gradients
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    """Return the fraction of images classified correctly (0.0-1.0)."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        predictions = model(images).argmax(dim=1)  # the digit with the highest score
        correct += (predictions == labels).sum().item()
        total += len(labels)
    return correct / total


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
) -> History:
    """Train for several epochs, measuring accuracy on `eval_loader` after each of them."""
    history = History(batch_losses=[], accuracies=[evaluate(model, eval_loader)])
    print(f"Before training: accuracy {history.accuracies[0]:.2%}")
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        start = time.perf_counter()
        epoch_losses = train_one_epoch(model, train_loader, loss_fn, optimizer)
        seconds = time.perf_counter() - start

        history.batch_losses += epoch_losses
        history.accuracies.append(evaluate(model, eval_loader))
        average_loss = sum(epoch_losses) / len(epoch_losses)
        print(
            f"  average loss {average_loss:.3f}, "
            f"accuracy {history.accuracies[-1]:.2%} ({seconds:.0f} s)"
        )
    return history
