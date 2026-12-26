"""One figure that follows a digit through the whole network."""

from pathlib import Path as FilePath

import torch
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from mnist_cnn.inspection import PATCH_SIZE, PATCH_STEP, SignalTrace

WIDTH, HEIGHT = 15.0, 9.4  # inches; all positions below are in inches too
MIDDLE = 4.45
INK, TEXT = "#191919", "#666666"
LINK, BAR, BAR_LIGHT = "#8fb8ea", "#257de0", "#c9c9c9"
GLOW = LinearSegmentedColormap.from_list("glow", [(1, 0.55, 0.1, 0), (1, 0.55, 0.1, 1)])

FIRST_SHOWN = 6
SECOND_SHOWN = 5
LINKS_PER_FILTER = 3


def save_signal_flow(
    trace: SignalTrace, first_filters: torch.Tensor, typical_patches: torch.Tensor, path: FilePath
) -> None:
    """Draw input -> first layer -> second layer -> scores for one image.

    Only the most influential filters are shown: second-layer filters with the most votes for
    the predicted digit, and first-layer filters that contributed the most to those.

    first_filters: (16, 3, 3), typical_patches: (32, 8, 8), what each second filter looks for.
    """
    second = trace.votes.topk(SECOND_SHOWN).indices.tolist()
    contributions = trace.first_to_second[second].clamp(min=0)  # (shown, 16)
    strongest = contributions.topk(LINKS_PER_FILTER, dim=1)
    links = torch.zeros_like(contributions).scatter(1, strongest.indices, strongest.values)
    first = sorted(links.sum(dim=0).topk(FIRST_SHOWN).indices.tolist())

    fig = Figure(figsize=(WIDTH, HEIGHT))
    canvas = fig.add_axes((0, 0, 1, 1))
    canvas.set_xlim(0, WIDTH)
    canvas.set_ylim(0, HEIGHT)
    canvas.axis("off")

    def tile(x: float, y: float, size: float) -> Axes:
        """Add square axes with the left edge at x, vertically centered at y."""
        ax = fig.add_axes((x / WIDTH, (y - size / 2) / HEIGHT, size / WIDTH, size / HEIGHT))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        return ax

    first_y = dict(zip(first, spread(FIRST_SHOWN, 1.28), strict=True))
    second_y = dict(zip(second, spread(SECOND_SHOWN, 1.54), strict=True))
    digit_y = spread(len(trace.scores), 0.74)

    headers = [
        (0.3, "Input", "28x28 pixels"),
        (3.7, "First layer: edges", "filter weights | where it fires"),
        (7.7, "Second layer: strokes and arcs", "what it looks for | where it fires"),
        (12.3, "Linear layer: scores", "sum of all votes for each digit"),
    ]
    for x, title, subtitle in headers:
        canvas.text(x, HEIGHT - 0.45, title, fontsize=13, color=INK, weight="bold")
        canvas.text(x, HEIGHT - 0.72, subtitle, fontsize=10, color=TEXT)

    tile(0.3, MIDDLE, 2.3).imshow(trace.image, cmap="gray", vmin=0, vmax=1)

    weight_limit = first_filters.abs().max().item()
    first_limit = trace.first_maps.max().item()
    for i, y in first_y.items():
        draw_link(canvas, (2.65, MIDDLE), (3.65, y), 1.2)
        canvas.text(3.7, y + 0.52, f"filter {i + 1}", fontsize=9, color=TEXT)
        tile(3.7, y, 0.9).imshow(
            first_filters[i], cmap="RdBu_r", vmin=-weight_limit, vmax=weight_limit
        )
        # A 3x3 filter: point (r, c) of the map is centered at pixel (r + 1, c + 1).
        draw_glow(tile(4.7, y, 0.9), trace.image, trace.first_maps[i], first_limit, 0.5, 26.5)

    second_limit = trace.second_maps[second].max().item()
    link_limit = links[:, first].max().item()
    vote_limit = trace.votes.max().item()
    for shown_index, (k, y) in enumerate(second_y.items()):
        for i in first:
            if links[shown_index, i] > 0:
                width = 6 * links[shown_index, i].item() / link_limit
                draw_link(canvas, (5.65, first_y[i]), (7.65, y), width)

        canvas.text(7.7, y + 0.64, f"filter {k + 1}", fontsize=9, color=TEXT)
        tile(7.7, y, 1.1).imshow(typical_patches[k], cmap="gray", vmin=0, vmax=1)
        # Point (r, c) of this map covers pixels 2r..2r+7, so its center is 2r + 3.5.
        ax = tile(8.95, y, 1.1)
        draw_glow(ax, trace.image, trace.second_maps[k], second_limit, 2.5, 24.5)
        row, column = trace.peaks[k]
        corner = (column * PATCH_STEP - 0.5, row * PATCH_STEP - 0.5)
        ax.add_patch(
            Rectangle(corner, PATCH_SIZE, PATCH_SIZE, fill=False, edgecolor="white", linewidth=1.5)
        )

        vote = trace.votes[k].item()
        draw_link(canvas, (10.1, y), (12.2, digit_y[trace.prediction]), 6 * vote / vote_limit)
        canvas.text(
            10.45,
            y,
            f"{vote:+.1f}",
            fontsize=10,
            color=INK,
            weight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )

    draw_scores(canvas, trace, digit_y)
    canvas.text(
        0.3,
        0.2,
        f"Orange: where the filter fires. White box: its strongest response. Line width: size of "
        f"the contribution to that response, or of the vote for {trace.prediction}. "
        f"Showing {FIRST_SHOWN} of {len(trace.first_maps)} and "
        f"{SECOND_SHOWN} of {len(trace.second_maps)} filters.",
        fontsize=9.5,
        color=TEXT,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")


def spread(count: int, step: float) -> list[float]:
    """Return `count` vertical positions, top to bottom, centered around the middle."""
    return [MIDDLE + step * ((count - 1) / 2 - i) for i in range(count)]


def draw_link(
    canvas: Axes, start: tuple[float, float], end: tuple[float, float], width: float
) -> None:
    """Draw a smooth curve from left to right."""
    bend = (start[0] + end[0]) / 2
    curve = Path(
        [start, (bend, start[1]), (bend, end[1]), end],
        [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4],
    )
    canvas.add_patch(
        PathPatch(curve, fill=False, edgecolor=LINK, linewidth=max(width, 0.6), alpha=0.8)
    )


def draw_glow(
    ax: Axes, image: torch.Tensor, feature_map: torch.Tensor, limit: float, low: float, high: float
) -> None:
    """Draw a dimmed digit and, on top of it, the places where a filter responds.

    `low` and `high` say which pixels the feature map covers, so that both line up.
    """
    ax.imshow(0.45 * image, cmap="gray", vmin=0, vmax=1)
    ax.imshow(feature_map, cmap=GLOW, vmin=0, vmax=limit, extent=(low, high, high, low))
    ax.set_xlim(-0.5, 27.5)
    ax.set_ylim(27.5, -0.5)


def draw_scores(canvas: Axes, trace: SignalTrace, digit_y: list[float]) -> None:
    """Draw a horizontal bar with the score of every digit."""
    scores = trace.scores.tolist()
    left, right = 12.95, 14.3
    low, high = min(0, *scores), max(scores)
    scale = (right - left) / (high - low)
    zero = left - low * scale
    canvas.plot([zero, zero], [digit_y[-1] - 0.3, digit_y[0] + 0.3], color=BAR_LIGHT, linewidth=1)
    for digit, (score, y) in enumerate(zip(scores, digit_y, strict=True)):
        chosen = digit == trace.prediction
        canvas.add_patch(
            Rectangle((zero, y - 0.13), score * scale, 0.26, color=BAR if chosen else BAR_LIGHT)
        )
        weight = "bold" if chosen else "normal"
        ink = INK if chosen else TEXT
        canvas.text(12.3, y, str(digit), fontsize=14, color=ink, weight=weight, va="center")
        canvas.text(
            14.85, y, f"{score:.1f}", fontsize=10, color=ink, weight=weight, va="center", ha="right"
        )
