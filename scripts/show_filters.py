"""Draw the 16 filters of the first layer and their responses to test images.

Saves an overview (all filters, one digit) and one image per filter (several digits).
Run scripts/train.py first, it saves the trained weights.

Usage:
    uv run python scripts/show_filters.py
"""

from pathlib import Path

import torch

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.plots import save_filter_responses, save_filters

MODEL_PATH = Path("outputs/model.pt")
OVERVIEW_PATH = Path("outputs/filters.png")
FILTERS_DIR = Path("outputs/filters")
DIGITS = [7, 0, 1, 4, 8]  # the first one is used in the overview


def main() -> None:
    model = DigitCNN()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    _, test_set = get_datasets()
    labels = test_set.targets.tolist()
    # The first test image of every chosen digit, stacked into one batch: (count, 1, 28, 28).
    images = torch.stack([test_set[labels.index(digit)][0] for digit in DIGITS])

    first_conv = model.layers[0]
    with torch.no_grad():
        feature_maps = torch.relu(first_conv(images))  # (count, 16, 26, 26)
    filters = first_conv.weight.detach()[:, 0]  # (16, 1, 3, 3) -> (16, 3, 3)

    save_filters(filters, images[0, 0], feature_maps[0], OVERVIEW_PATH)
    print(f"saved: {OVERVIEW_PATH}")

    weight_limit = filters.abs().max().item()
    response_limit = feature_maps.max().item()
    for i, weights in enumerate(filters):
        save_filter_responses(
            title=f"filter {i + 1}",
            weights=weights,
            images=images[:, 0],
            feature_maps=feature_maps[:, i],
            weight_limit=weight_limit,
            response_limit=response_limit,
            path=FILTERS_DIR / f"filter_{i + 1:02d}.png",
        )
    print(f"saved: {len(filters)} images in {FILTERS_DIR}/")


if __name__ == "__main__":
    main()
