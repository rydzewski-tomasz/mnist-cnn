"""Training and evaluation loops."""

import torch
from torch import nn
from torch.utils.data import DataLoader

LOG_EVERY = 200  # batches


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
