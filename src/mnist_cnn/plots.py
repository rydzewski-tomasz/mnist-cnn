"""Plots of the training progress and of what the network has learned."""

import math
from pathlib import Path

import matplotlib
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from torch import nn

LINE = "#257de0"
LINE_LIGHT = "#b7d3f6"
TEXT = "#666666"
GRID = "#e7e7e7"
SMOOTHING_WINDOW = 50  # batches


def moving_average(values: list[float], window: int) -> list[float]:
    """Average each value with up to `window - 1` values before it."""
    averages = []
    for end in range(1, len(values) + 1):
        recent = values[max(0, end - window) : end]
        averages.append(sum(recent) / len(recent))
    return averages


def save_training_curves(batch_losses: list[float], accuracies: list[float], path: Path) -> None:
    """Save a figure with the loss of every batch and the test accuracy after every epoch.

    `accuracies[0]` is the accuracy before training, `accuracies[1]` after epoch 1, and so on.
    """
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    loss_ax, accuracy_ax = fig.subplots(1, 2)

    batches = range(1, len(batch_losses) + 1)
    loss_ax.plot(batches, batch_losses, color=LINE_LIGHT, linewidth=0.8, label="single batch")
    loss_ax.plot(
        batches,
        moving_average(batch_losses, SMOOTHING_WINDOW),
        color=LINE,
        linewidth=2,
        label=f"average of last {SMOOTHING_WINDOW} batches",
    )
    loss_ax.set_title("Training loss", loc="left")
    loss_ax.set_xlabel("batch")
    loss_ax.set_ylabel("cross-entropy loss")
    loss_ax.legend(frameon=False, labelcolor=TEXT)

    epochs = range(len(accuracies))
    percentages = [100 * accuracy for accuracy in accuracies]
    accuracy_ax.plot(epochs, percentages, color=LINE, linewidth=2, marker="o", markersize=8)
    for epoch, percentage in zip(epochs, percentages, strict=True):
        accuracy_ax.annotate(
            f"{percentage:.1f}%",
            (epoch, percentage),
            xytext=(0, -20 if epoch == 0 else 10),  # keep the first label off the line
            textcoords="offset points",
            ha="center",
            color=TEXT,
        )
    accuracy_ax.set_title("Test accuracy", loc="left")
    accuracy_ax.set_xlabel("epochs completed")
    accuracy_ax.set_ylabel("correct answers (%)")
    accuracy_ax.set_xticks(epochs)
    accuracy_ax.set_yticks(range(0, 101, 20))
    accuracy_ax.margins(x=0.1)

    for ax in (loss_ax, accuracy_ax):
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT, length=0)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
    accuracy_ax.set_ylim(0, 110)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def draw_filter(ax: Axes, weights: torch.Tensor, limit: float) -> None:
    """Draw filter weights as colored squares: red is positive, blue is negative."""
    ax.imshow(weights, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.axis("off")
    for y in range(weights.shape[0]):
        for x in range(weights.shape[1]):
            value = weights[y, x].item()
            color = "white" if abs(value) > 0.6 * limit else "#191919"
            ax.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=8, color=color)


def save_filters(
    filters: torch.Tensor, image: torch.Tensor, feature_maps: torch.Tensor, path: Path
) -> None:
    """Save a figure pairing every first-layer filter with its response to one image.

    filters: (count, 3, 3), image: (28, 28), feature_maps: (count, 26, 26), after ReLU.
    """
    columns = 8
    rows = -(-len(filters) // columns)  # division rounded up
    fig = Figure(figsize=(13, 3.4 * rows), layout="constrained")
    image_part, grid_part = fig.subfigures(1, 2, width_ratios=[1.6, columns])

    image_ax = image_part.subplots()
    image_ax.imshow(image, cmap="gray")
    image_ax.set_title("input image", color=TEXT)
    image_ax.axis("off")

    # One scale for all filters and one for all maps, so that they can be compared.
    weight_limit = filters.abs().max().item()
    response_limit = feature_maps.max().item()
    axes = grid_part.subplots(2 * rows, columns)
    for ax in axes.flat:
        ax.axis("off")
    for i, (weights, feature_map) in enumerate(zip(filters, feature_maps, strict=True)):
        row, column = divmod(i, columns)
        filter_ax, map_ax = axes[2 * row, column], axes[2 * row + 1, column]
        draw_filter(filter_ax, weights, weight_limit)
        silent = feature_map.max().item() == 0
        filter_ax.set_title(f"filter {i + 1}" + (" (silent)" if silent else ""), color=TEXT)
        map_ax.imshow(feature_map, cmap="gray", vmin=0, vmax=response_limit)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def save_filter_responses(
    title: str,
    weights: torch.Tensor,
    images: torch.Tensor,
    feature_maps: torch.Tensor,
    weight_limit: float,
    response_limit: float,
    path: Path,
) -> None:
    """Save a figure with one filter and its responses to several images.

    weights: (3, 3), images: (count, 28, 28), feature_maps: (count, 26, 26), after ReLU.
    The limits set the color scales; pass the same ones for every filter to compare figures.
    """
    count = len(images)
    fig = Figure(figsize=(2.4 + 1.7 * count, 4.2), layout="constrained")
    filter_part, grid_part = fig.subfigures(1, 2, width_ratios=[2.4, 1.7 * count])

    filter_ax = filter_part.subplots()
    draw_filter(filter_ax, weights, weight_limit)
    filter_ax.set_title(title, color=TEXT)

    axes = grid_part.subplots(2, count, squeeze=False)
    for column, (image, feature_map) in enumerate(zip(images, feature_maps, strict=True)):
        image_ax, map_ax = axes[:, column]
        image_ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        map_ax.imshow(feature_map, cmap="gray", vmin=0, vmax=response_limit)
        map_ax.set_title(f"max {feature_map.max().item():.2f}", color=TEXT, fontsize=10)
        image_ax.axis("off")
        map_ax.axis("off")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def save_loss_comparison(
    batch_losses: dict[str, list[float]], colors: dict[str, str], path: Path
) -> None:
    """Save a figure with one smoothed training loss line per run. Keys are run names."""
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    for name, losses in batch_losses.items():
        ax.plot(
            range(1, len(losses) + 1),
            moving_average(losses, SMOOTHING_WINDOW),
            color=colors[name],
            linewidth=2,
            label=name,
        )
    ax.set_title(f"Training loss (average of last {SMOOTHING_WINDOW} batches)", loc="left")
    ax.set_xlabel("batch", color=TEXT)
    ax.set_ylabel("cross-entropy loss", color=TEXT)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT, length=0)
    ax.legend(frameon=False, labelcolor=TEXT)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def save_top_patches(patches: torch.Tensor, responses: torch.Tensor, path: Path) -> None:
    """Save a figure with the image patches that excite each filter the most.

    patches: (filters, patches per filter, height, width), strongest patch first.
    responses: (filters,), the strongest response of each filter.
    """
    columns = 4
    rows = -(-len(patches) // columns)  # division rounded up
    fig = Figure(figsize=(3.4 * columns, 0.85 * rows), layout="constrained")
    axes = fig.subplots(rows, columns)
    for ax in axes.flat:
        ax.axis("off")

    colors = matplotlib.colormaps["gray"].with_extremes(bad=LINE_LIGHT)
    for i, (ax, filter_patches) in enumerate(zip(axes.flat, patches, strict=True)):
        response = responses[i].item()
        label = f"max {response:.1f}" if response > 0 else "never active"
        ax.set_title(f"filter {i + 1}, {label}", color=TEXT, fontsize=9, loc="left")
        # Frame every patch with NaN pixels, drawn in the "bad" color.
        framed = nn.functional.pad(filter_patches, (0, 1, 1, 1), value=math.nan)
        strip = nn.functional.pad(torch.cat(list(framed), dim=1), (1, 0), value=math.nan)
        if response == 0:
            strip = torch.full_like(strip, 0.9)  # there is nothing meaningful to show
        ax.imshow(strip, cmap=colors, vmin=0, vmax=1, interpolation="nearest")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def save_mistakes(images: torch.Tensor, captions: list[str], path: Path) -> None:
    """Save a grid of misclassified digits. images: (count, 28, 28), one caption per image."""
    columns = 14
    rows = -(-len(images) // columns)  # division rounded up
    fig = Figure(figsize=(0.95 * columns, 1.15 * rows), layout="constrained")
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, caption in zip(
        axes.flat, images, captions, strict=False
    ):  # some axes stay empty
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(caption, color=TEXT, fontsize=10)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
