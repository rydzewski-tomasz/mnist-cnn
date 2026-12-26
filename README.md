# mnist-cnn

A small convolutional neural network (CNN) that recognizes handwritten digits from the
[MNIST](https://en.wikipedia.org/wiki/MNIST_database) dataset, written from scratch in PyTorch.

The goal is not a state-of-the-art score but a clear, readable training loop that shows every
moving part of supervised deep learning: data loading, the model, the loss, backpropagation,
the optimizer, and evaluation. It runs on a CPU in a few minutes.

![A handwritten 7 followed through both convolutional layers to the final scores](docs/signal_7.png)

*What the trained network does with a 7: edges, then strokes and arcs, then votes for each digit.*

> **Status:** work in progress.

## Roadmap

- [x] Project setup, data loading, sample visualization
- [x] CNN model
- [x] Training loop (cross-entropy loss, Adam) and evaluation on the test set
- [x] Training curves (loss and accuracy)
- [x] Visualizing learned first-layer filters
- [x] Experiment: Adam vs. plain SGD
- [x] Tests and CI

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11. PyTorch is installed as a CPU-only build.

```bash
uv sync
```

## Usage

Download MNIST (~11 MB, first run only), print dataset facts and save a grid of sample digits
to `outputs/samples.png`:

```bash
uv run python scripts/show_samples.py
```

Train the network for 3 epochs (under a minute on an 8-core CPU, about 98% test accuracy) and save
the loss and accuracy plots to `outputs/training_curves.png`:

```bash
uv run python scripts/train.py
```

Draw the learned first-layer filters and their responses to a few digits (`outputs/filters.png`,
`outputs/filters/`):

```bash
uv run python scripts/show_filters.py
```

Show which image pieces excite the second-layer filters (`outputs/second_layer.png`), and follow
digits through the whole network as in the figure above (`outputs/signal/`):

```bash
uv run python scripts/show_second_layer.py
uv run python scripts/show_signal.py
```

## Development

```bash
uv run pytest
uv run --group lint ruff check
uv run --group lint ruff format
```

## Experiment: Adam vs. plain SGD

```bash
uv run python scripts/compare_optimizers.py
```

Accuracy on 10,000 validation images held out from the training set. Every run starts from the
same weights and sees the same batches (one seed, so differences of a few images are noise):

| Optimizer | Learning rate | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|---|
| Adam | 0.001 | 96.77% | 97.94% | 97.82% |
| SGD | 0.001 | 32.66% | 65.26% | 74.35% |
| SGD | 0.01 | 88.24% | 92.96% | 94.99% |
| SGD | 0.1 | 95.50% | 97.58% | 97.86% |

SGD matches Adam here, but only with a well-chosen learning rate.

## Project structure

```
src/mnist_cnn/   library code (data loading, model, training)
scripts/         command-line entry points
docs/            images used in this README
tests/           unit tests
data/            downloaded dataset (git-ignored)
outputs/         generated images and checkpoints (git-ignored)
```

## License

[MIT](LICENSE)
