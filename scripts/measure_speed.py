"""Measure how long the networks from both filter studies take to train and to use.

Usage:
    uv run python scripts/measure_speed.py
"""

import contextlib
import io
import statistics
import time

import torch
from study_filter_counts import VARIANTS as COUNT_VARIANTS
from study_filter_sizes import VARIANTS as SIZE_VARIANTS
from torch import nn
from torch.utils.data import DataLoader

from mnist_cnn.study import BATCH_SIZE, LEARNING_RATE, split_train_set
from mnist_cnn.train import train_one_epoch

VARIANTS = COUNT_VARIANTS | SIZE_VARIANTS
EPOCH_ROUNDS = 3
SINGLE_IMAGE_RUNS = 500


def time_epoch(model: nn.Module, loader: DataLoader) -> float:
    """Return the duration of one training epoch in seconds."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer)
    return time.perf_counter() - start


@torch.no_grad()
def time_single_image(model: nn.Module, image: torch.Tensor) -> float:
    """Return the median time of classifying one image, in milliseconds."""
    model.eval()
    times = []
    for _ in range(SINGLE_IMAGE_RUNS):
        start = time.perf_counter()
        model(image)
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def main() -> None:
    train_set, _ = split_train_set()
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    image = train_set[0][0].unsqueeze(0)

    epoch_times = {name: [] for name in VARIANTS}
    for _ in range(EPOCH_ROUNDS):  # rounds, so that a busy moment does not hit just one variant
        for name, create_model in VARIANTS.items():
            epoch_times[name].append(time_epoch(create_model(), loader))

    print("variant      parameters  one epoch  one image")
    for name, create_model in VARIANTS.items():
        model = create_model()
        parameters = sum(p.numel() for p in model.parameters())
        print(
            f"{name:11s}  {parameters:10,}  "
            f"{statistics.median(epoch_times[name]):7.1f} s  "
            f"{time_single_image(model, image):6.2f} ms"
        )


if __name__ == "__main__":
    main()
