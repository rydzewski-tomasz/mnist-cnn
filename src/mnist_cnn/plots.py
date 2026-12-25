"""Plots of the training progress."""

from pathlib import Path

from matplotlib.figure import Figure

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
    for epoch, percentage in zip(epochs, percentages):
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
