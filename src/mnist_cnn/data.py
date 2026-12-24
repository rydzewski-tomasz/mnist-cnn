"""Loading the MNIST dataset.

MNIST: 70,000 grayscale images of handwritten digits (0-9), 28x28 pixels each.
60,000 are used for training and 10,000 are held out for testing.
"""

from pathlib import Path

from torchvision import datasets, transforms

DEFAULT_DATA_DIR = Path("data")


def get_datasets(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[datasets.MNIST, datasets.MNIST]:
    """Return (train, test) MNIST datasets, downloading them on first use (~11 MB).

    Each item is a pair (image, label):
    - image: float tensor of shape (1, 28, 28) with values in [0, 1]
      (1 channel because the images are grayscale),
    - label: int, the digit shown in the image (0-9).
    """
    to_tensor = transforms.ToTensor()  # uint8 pixels 0-255 -> float tensor 0.0-1.0
    train = datasets.MNIST(data_dir, train=True, download=True, transform=to_tensor)
    test = datasets.MNIST(data_dir, train=False, download=True, transform=to_tensor)
    return train, test
