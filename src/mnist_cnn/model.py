"""A small convolutional neural network for 28x28 grayscale digits."""

import torch
from torch import nn


class DigitCNN(nn.Module):
    """Two convolutional blocks followed by one linear layer (12,810 parameters by default).

    `first_filters` and `second_filters` set the number of filters in both convolutions,
    `first_size` and `second_size` their width and height (an odd number).
    Filters larger than 3x3 get a frame of zeros around their input, so that the feature maps
    have the same size for every filter size.

    Input: float tensor of shape (batch, 1, 28, 28).
    Output: tensor of shape (batch, 10) with one raw score (logit) per digit.
    Softmax is not applied here because PyTorch's cross-entropy loss does it internally.
    """

    def __init__(
        self,
        first_filters: int = 16,
        second_filters: int = 32,
        first_size: int = 3,
        second_size: int = 3,
    ) -> None:
        super().__init__()
        # Shapes in the comments are (channels, height, width), without the batch dimension,
        # for the default number of filters.
        self.layers = nn.Sequential(
            nn.Conv2d(  # -> (16, 26, 26)
                in_channels=1,
                out_channels=first_filters,
                kernel_size=first_size,
                padding=max(first_size // 2 - 1, 0),
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # -> (16, 13, 13)
            nn.Conv2d(  # -> (32, 11, 11)
                in_channels=first_filters,
                out_channels=second_filters,
                kernel_size=second_size,
                padding=max(second_size // 2 - 1, 0),
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # -> (32, 5, 5)
            nn.Flatten(),  # -> 800
            nn.Linear(in_features=second_filters * 5 * 5, out_features=10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)


class WholeImageNet(nn.Module):
    """A network without convolutions, for comparison (12,730 parameters).

    A 28x28 filter fits into a 28x28 image in only one place, so it is the same thing as
    a neuron connected to all pixels. 16 of them are followed by the usual 10 scores.
    """

    def __init__(self, filters: int = 16) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),  # -> 784
            nn.Linear(in_features=28 * 28, out_features=filters),
            nn.ReLU(),
            nn.Linear(in_features=filters, out_features=10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)
