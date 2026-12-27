"""A small convolutional neural network for 28x28 grayscale digits."""

import torch
from torch import nn


class DigitCNN(nn.Module):
    """Two convolutional blocks followed by one linear layer (12,810 parameters by default).

    `first_filters` and `second_filters` set the number of filters in both convolutions.

    Input: float tensor of shape (batch, 1, 28, 28).
    Output: tensor of shape (batch, 10) with one raw score (logit) per digit.
    Softmax is not applied here because PyTorch's cross-entropy loss does it internally.
    """

    def __init__(self, first_filters: int = 16, second_filters: int = 32) -> None:
        super().__init__()
        # Shapes in the comments are (channels, height, width), without the batch dimension,
        # for the default number of filters.
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=first_filters, kernel_size=3),  # -> (16, 26, 26)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # -> (16, 13, 13)
            nn.Conv2d(  # -> (32, 11, 11)
                in_channels=first_filters, out_channels=second_filters, kernel_size=3
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # -> (32, 5, 5)
            nn.Flatten(),  # -> 800
            nn.Linear(in_features=second_filters * 5 * 5, out_features=10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)
