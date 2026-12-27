"""Draw all test images that the final network gets wrong, the most confident mistakes first.

Run scripts/train_final.py first, it saves the trained weights.

Usage:
    uv run python scripts/show_mistakes.py
"""

from collections import Counter
from pathlib import Path

import torch
from choose_epochs import FINAL_NETWORK
from torch.utils.data import DataLoader

from mnist_cnn.data import get_datasets
from mnist_cnn.model import DigitCNN
from mnist_cnn.plots import save_mistakes

MODEL_PATH = Path("outputs/final_model.pt")
MISTAKES_PATH = Path("outputs/mistakes.png")


def main() -> None:
    model = DigitCNN(**FINAL_NETWORK)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    _, test_set = get_datasets()
    images, labels = next(iter(DataLoader(test_set, batch_size=len(test_set))))
    with torch.no_grad():
        confidences, predictions = model(images).softmax(dim=1).max(dim=1)

    wrong = (predictions != labels).nonzero().flatten()
    wrong = wrong[confidences[wrong].argsort(descending=True)]
    pairs = list(zip(labels[wrong].tolist(), predictions[wrong].tolist(), strict=True))

    save_mistakes(images[wrong, 0], [f"{true} → {said}" for true, said in pairs], MISTAKES_PATH)
    print(
        f"{len(wrong)} mistakes, {(confidences[wrong] > 0.99).sum().item()} of them over 99% sure"
    )
    print("most common (digit, network's answer):", Counter(pairs).most_common(6))
    print("mistakes per digit:", sorted(Counter(true for true, _ in pairs).items()))
    print(f"saved: {MISTAKES_PATH}")


if __name__ == "__main__":
    main()
