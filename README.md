# mnist-cnn

A small convolutional neural network (CNN) that recognizes handwritten digits from the
[MNIST](https://en.wikipedia.org/wiki/MNIST_database) dataset, written from scratch in PyTorch.

The goal is not a state-of-the-art score but a clear, readable training loop that shows every
moving part of supervised deep learning: data loading, the model, the loss, backpropagation,
the optimizer, and evaluation. It runs on a CPU in a few minutes.

> **Status:** work in progress.

## Roadmap

- [x] Project setup, data loading, sample visualization
- [x] CNN model
- [x] Training loop (cross-entropy loss, Adam) and evaluation on the test set
- [x] Training curves (loss and accuracy)
- [x] Visualizing learned first-layer filters
- [ ] Experiment: Adam vs. plain SGD
- [ ] Tests and CI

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

## Project structure

```
src/mnist_cnn/   library code (data loading, model, training)
scripts/         command-line entry points
tests/           unit tests
data/            downloaded dataset (git-ignored)
outputs/         generated images and checkpoints (git-ignored)
```

## License

[MIT](LICENSE)
