"""Show what the 32 filters of the second convolutional layer look for.

Their weights combine 16 feature maps, so they are hard to read directly. Instead, for every
filter this script finds the pieces of test images that trigger its strongest responses.
Run scripts/train.py first, it saves the trained weights.

Usage:
    uv run python scripts/show_second_layer.py
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.inspection import find_top_patches
from mnist_cnn.model import DigitCNN
from mnist_cnn.plots import save_top_patches

MODEL_PATH = Path("outputs/model.pt")
PATCHES_PATH = Path("outputs/second_layer.png")
PATCHES_PER_FILTER = 8


def main() -> None:
    model = DigitCNN()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    _, test_set = get_datasets()
    images, _ = next(iter(DataLoader(test_set, batch_size=len(test_set))))
    patches, responses = find_top_patches(model, images, PATCHES_PER_FILTER)

    save_top_patches(patches, responses, PATCHES_PATH)
    print(f"saved: {PATCHES_PATH}")


if __name__ == "__main__":
    main()
