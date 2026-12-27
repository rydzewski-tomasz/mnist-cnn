"""Train networks with different numbers of filters and compare them.

Only one layer changes at a time, except for the largest network, where both are doubled.
Every variant is trained several times from different random weights, because a single run cannot
tell a better network from a lucky start.

Usage:
    uv run python scripts/study_filter_counts.py
"""

from functools import partial
from pathlib import Path

from mnist_cnn.model import DigitCNN
from mnist_cnn.study import run_study

RESULTS_PATH = Path("outputs/filter_counts.json")

# "first layer + second layer"
VARIANTS = {
    f"{first} + {second}": partial(DigitCNN, first_filters=first, second_filters=second)
    for first, second in [
        (4, 32),
        (8, 32),
        (16, 32),
        (32, 32),
        (16, 8),
        (16, 16),
        (16, 64),
        (32, 64),
    ]
}

if __name__ == "__main__":
    run_study(VARIANTS, RESULTS_PATH)
