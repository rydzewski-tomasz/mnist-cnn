"""Follow digits through the network, from pixels to scores, one figure per digit.

Run scripts/train.py first, it saves the trained weights.

Usage:
    uv run python scripts/show_signal.py              # the first test image of every digit
    uv run python scripts/show_signal.py --index 0 1  # chosen test images
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.inspection import find_top_patches, trace_signal
from mnist_cnn.model import DigitCNN
from mnist_cnn.signal_plot import save_signal_flow

MODEL_PATH = Path("outputs/model.pt")
OUTPUT_DIR = Path("outputs/signal")
TYPICAL_PATCHES = 100  # averaged to show what a second-layer filter looks for


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index", type=int, nargs="+", help="positions in the test set")
    args = parser.parse_args()

    model = DigitCNN()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    _, test_set = get_datasets()
    images, labels = next(iter(DataLoader(test_set, batch_size=len(test_set))))
    labels = labels.tolist()
    if args.index:
        figures = {f"signal_index_{index}.png": index for index in args.index}
    else:
        figures = {f"signal_{digit}.png": labels.index(digit) for digit in range(10)}

    patches, _ = find_top_patches(model, images, TYPICAL_PATCHES)
    typical_patches = patches.mean(dim=1)
    first_filters = model.layers[0].weight.detach()[:, 0]

    for name, index in figures.items():
        trace = trace_signal(model, images[index])
        save_signal_flow(trace, first_filters, typical_patches, OUTPUT_DIR / name)
        print(f"saved: {OUTPUT_DIR / name}  (digit {labels[index]}, network: {trace.prediction})")


if __name__ == "__main__":
    main()
