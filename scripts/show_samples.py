"""Print basic facts about MNIST and save a grid of sample digits.

Usage:
    uv run python scripts/show_samples.py
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to a file, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from mnist_cnn.data import DEFAULT_DATA_DIR, get_datasets  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("outputs/samples.png"))
    parser.add_argument("--count", type=int, default=16, help="number of digits to show")
    args = parser.parse_args()

    train, test = get_datasets(args.data_dir)
    image, label = train[0]

    print(f"train images: {len(train):,}")
    print(f"test images:  {len(test):,}")
    print(f"one image:    shape {tuple(image.shape)}, values {image.min():.1f}-{image.max():.1f}")
    print(f"its label:    {label}")
    counts = Counter(train.targets.tolist())
    print("train images per digit:", dict(sorted(counts.items())))

    cols = 8
    rows = (args.count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.4))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < args.count:
            img, lbl = train[i]
            ax.imshow(img.squeeze(0), cmap="gray")
            ax.set_title(str(lbl))
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
