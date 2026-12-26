"""Switch off first-layer filters one at a time and measure how much the network needs them.

A filter is switched off by zeroing the second-layer weights that read its feature map.
The rest of the network is not retrained. Run scripts/train.py first, it saves the weights.

Usage:
    uv run python scripts/ablate_filters.py
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.train import evaluate

MODEL_PATH = Path("outputs/model.pt")


def main() -> None:
    model = DigitCNN()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    _, test_set = get_datasets()
    images, labels = next(iter(DataLoader(test_set, batch_size=len(test_set))))
    loader = [(images, labels)]  # everything is already in memory, as one batch

    with torch.no_grad():
        # The strongest response of every filter in every image: (images, 16).
        strongest = model.layers[:2](images).amax(dim=(2, 3))

    second_conv_weights = model.layers[3].weight.data  # (32, 16, 3, 3)
    original = second_conv_weights.clone()

    print(f"all filters on: {evaluate(model, loader):.2%}\n")
    print("filter  max response  fires on images  accuracy without it")
    for i in range(strongest.shape[1]):
        second_conv_weights[:, i] = 0
        accuracy = evaluate(model, loader)
        second_conv_weights.copy_(original)
        fires_on = (strongest[:, i] > 0).float().mean().item()
        print(f"{i + 1:6d}  {strongest[:, i].max():12.2f}  {fires_on:15.1%}  {accuracy:19.2%}")


if __name__ == "__main__":
    main()
