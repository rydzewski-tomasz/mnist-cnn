"""Looking inside a trained DigitCNN: what its filters respond to and how they vote."""

from dataclasses import dataclass

import torch

from mnist_cnn.model import DigitCNN

# One output of the second layer depends on an 8x8 piece of the image, and neighboring
# outputs look at pieces shifted by 2 pixels (because of the max pooling in between).
PATCH_SIZE = 8
PATCH_STEP = 2


@torch.no_grad()
def find_top_patches(
    model: DigitCNN, images: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the image pieces that trigger the strongest responses of second-layer filters.

    images: (n, 1, 28, 28). Each image contributes at most one patch per filter.
    Returns patches (32, count, 8, 8), strongest first, and the strongest responses (32,).
    """
    feature_maps = model.layers[:5](images)  # up to the second ReLU: (n, 32, 11, 11)
    map_width = feature_maps.shape[-1]
    responses, positions = feature_maps.flatten(start_dim=2).max(dim=2)  # (n, 32)

    patches = []
    for i in range(feature_maps.shape[1]):
        filter_patches = []
        for image_index in responses[:, i].topk(count).indices.tolist():
            row, column = divmod(positions[image_index, i].item(), map_width)
            y, x = row * PATCH_STEP, column * PATCH_STEP
            filter_patches.append(images[image_index, 0, y : y + PATCH_SIZE, x : x + PATCH_SIZE])
        patches.append(torch.stack(filter_patches))
    return torch.stack(patches), responses.amax(dim=0)


@dataclass
class SignalTrace:
    """Everything the network computed for one image, and what influenced what."""

    image: torch.Tensor  # (28, 28)
    first_maps: torch.Tensor  # (16, 26, 26), after ReLU
    second_maps: torch.Tensor  # (32, 11, 11), after ReLU
    scores: torch.Tensor  # (10,)
    peaks: list[tuple[int, int]]  # (row, column) of the strongest response in each second map
    first_to_second: torch.Tensor  # (32, 16): what each first map added to that response
    votes: torch.Tensor  # (32,): what each second map added to the score of the predicted digit

    @property
    def prediction(self) -> int:
        return self.scores.argmax().item()


@torch.no_grad()
def trace_signal(model: DigitCNN, image: torch.Tensor) -> SignalTrace:
    """Run one image of shape (1, 28, 28) through the network and record the way."""
    batch = image.unsqueeze(0)
    first_maps = model.layers[:2](batch)[0]
    first_pooled = model.layers[:3](batch)[0]  # (16, 13, 13)
    second_maps = model.layers[:5](batch)[0]
    flat = model.layers[:7](batch)[0]  # (800,)
    scores = model(batch)[0]

    peaks = []
    first_to_second = []
    for second_map, weights in zip(second_maps, model.layers[3].weight, strict=True):
        row, column = divmod(second_map.argmax().item(), second_map.shape[1])
        window = first_pooled[:, row : row + 3, column : column + 3]
        peaks.append((row, column))
        first_to_second.append((window * weights).sum(dim=(1, 2)))

    votes = flat * model.layers[7].weight[scores.argmax()]
    return SignalTrace(
        image=image[0],
        first_maps=first_maps,
        second_maps=second_maps,
        scores=scores,
        peaks=peaks,
        first_to_second=torch.stack(first_to_second),
        votes=votes.view(len(second_maps), -1).sum(dim=1),
    )
