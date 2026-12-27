"""Train networks with different filter sizes and compare them.

The number of filters stays the same (16 and 32). Larger filters get a frame of zeros around their
input, so the feature maps and the linear layer have the same size in every variant.

Two extremes are included: 1x1 filters, which see a single pixel, and filters as large as the whole
image, which turn the network into one without convolutions.

Usage:
    uv run python scripts/study_filter_sizes.py
"""

from functools import partial
from pathlib import Path

from torch import nn

from mnist_cnn.model import DigitCNN, WholeImageNet
from mnist_cnn.study import run_study

RESULTS_PATH = Path("outputs/filter_sizes.json")

# "first layer + second layer"
VARIANTS = {
    f"{first}x{first} + {second}x{second}": partial(DigitCNN, first_size=first, second_size=second)
    for first, second in [(3, 3), (5, 3), (7, 3), (3, 5), (5, 5)]
}
# 1x1 filters do not shrink the image, so cut off its empty 1-pixel border to get 26x26 maps too.
VARIANTS["1x1 + 3x3"] = lambda: nn.Sequential(nn.ZeroPad2d(-1), DigitCNN(first_size=1))
VARIANTS["whole image"] = WholeImageNet

if __name__ == "__main__":
    run_study(VARIANTS, RESULTS_PATH)
