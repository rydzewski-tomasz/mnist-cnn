"""Measure how long the networks from the filter count study take to train and to use.

Usage:
    uv run python scripts/measure_speed.py
"""

import contextlib
import io
import statistics
import time

import torch
from study_filter_counts import BATCH_SIZE, LEARNING_RATE, VALIDATION_SIZE, VARIANTS
from torch import nn
from torch.utils.data import DataLoader, Subset

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.train import train_one_epoch

EPOCH_ROUNDS = 3
SINGLE_IMAGE_RUNS = 500


def time_epoch(model: DigitCNN, loader: DataLoader) -> float:
    """Return the duration of one training epoch in seconds."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer)
    return time.perf_counter() - start


@torch.no_grad()
def time_single_image(model: DigitCNN, image: torch.Tensor) -> float:
    """Return the median time of classifying one image, in milliseconds."""
    model.eval()
    times = []
    for _ in range(SINGLE_IMAGE_RUNS):
        start = time.perf_counter()
        model(image)
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def main() -> None:
    train_set, _ = get_datasets()
    train_set = Subset(train_set, range(len(train_set) - VALIDATION_SIZE))
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    image = train_set[0][0].unsqueeze(0)

    epoch_times = {variant: [] for variant in VARIANTS}
    for _ in range(EPOCH_ROUNDS):  # rounds, so that a busy moment does not hit just one variant
        for variant in VARIANTS:
            epoch_times[variant].append(time_epoch(DigitCNN(*variant), loader))

    print("filters  parameters  one epoch  one image")
    for variant in VARIANTS:
        model = DigitCNN(*variant)
        parameters = sum(p.numel() for p in model.parameters())
        print(
            f"{variant[0]:2d} + {variant[1]:2d}  {parameters:10,}  "
            f"{statistics.median(epoch_times[variant]):7.1f} s  "
            f"{time_single_image(model, image):6.2f} ms"
        )


if __name__ == "__main__":
    main()
