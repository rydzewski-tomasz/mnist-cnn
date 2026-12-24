"""A small convolutional neural network for 28x28 grayscale digits."""

import torch
from torch import nn


class DigitCNN(nn.Module):
    """Two convolutional blocks followed by one linear layer (12,810 parameters).

    Input: float tensor of shape (batch, 1, 28, 28).
    Output: tensor of shape (batch, 10) with one raw score (logit) per digit.
    Softmax is not applied here because PyTorch's cross-entropy loss does it internally.
    """

    def __init__(self) -> None:
        super().__init__()
        # Shapes in the comments are (channels, height, width), without the batch dimension.
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3),  # -> (16, 26, 26)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # -> (16, 13, 13)
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3),  # -> (32, 11, 11)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # -> (32, 5, 5)
            nn.Flatten(),  # -> 800
            nn.Linear(in_features=32 * 5 * 5, out_features=10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)
