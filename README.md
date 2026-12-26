# mnist-cnn

A small convolutional neural network (CNN) that recognizes handwritten digits from the
[MNIST](https://en.wikipedia.org/wiki/MNIST_database) dataset, written from scratch in PyTorch.

The goal is not a state-of-the-art score but a clear, readable training loop that shows every
moving part of supervised deep learning: data loading, the model, the loss, backpropagation,
the optimizer, and evaluation. It runs on a CPU in a few minutes.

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
digits through the whole network as in the figures below (`outputs/signal/`):

```bash
uv run python scripts/show_second_layer.py
uv run python scripts/show_signal.py
```

Switch off first-layer filters one at a time and measure the accuracy without each of them:

```bash
uv run python scripts/ablate_filters.py
```

## Development

```bash
uv run pytest
uv run --group lint ruff check
uv run --group lint ruff format
```

## Baseline results

The network has 12,810 parameters: two convolutional layers with 3x3 filters (16 and 32 of them),
each followed by ReLU and 2x2 max pooling, and one linear layer. Trained with Adam (learning rate
0.001, batches of 64, seed 0):

| Epoch | Average training loss | Test accuracy |
|---|---|---|
| before training | - | 11.72% |
| 1 | 0.254 | 97.40% |
| 2 | 0.080 | 97.82% |
| 3 | 0.061 | **98.11%** |

![Training loss per batch and test accuracy per epoch](docs/training_curves.png)

## How a digit travels through the network

The first layer finds edges, the second one combines them into strokes and arcs, and the linear
layer lets each of them vote for or against every digit. Here is a 7. Orange marks the places where
a filter responds, and line width shows how much it contributes:

![A handwritten 7 followed through both convolutional layers to the final scores](docs/signal/7.png)

More digits (click to expand):

<details>
<summary>0: arcs and slanted edges around the ring</summary>

![A handwritten 0 followed through the network](docs/signal/0.png)

</details>
<details>
<summary>2: the horizontal base brings the most votes</summary>

![A handwritten 2 followed through the network](docs/signal/2.png)

</details>
<details>
<summary>4: mostly vertical strokes</summary>

![A handwritten 4 followed through the network](docs/signal/4.png)

</details>

And two mistakes. The network was more than 99% sure both times, so a high softmax probability does
not guarantee a correct answer:

<details>
<summary>A 5 taken for a 3: the top bar of the 5 is missing</summary>

![A handwritten 5 classified as 3](docs/signal/mistake_5_as_3.png)

</details>
<details>
<summary>A 2 taken for a 7: the thick top stroke looks like the bar of a 7</summary>

![A handwritten 2 classified as 7](docs/signal/mistake_2_as_7.png)

</details>

## Dead filters

These are the 16 filters of the first layer (red: positive weights, blue: negative) and, below each
of them, its response to a 7:

![First-layer filters and their responses; filters 1 and 7 are silent](docs/filters.png)

Many became edge detectors: filter 12, for example, looks for the bottom edge of a horizontal
stroke. Filters 1 and 7 show nothing at all, and it is not just this image. Switching filters off
in the trained network, one at a time, shows how much each of them matters:

| Filter switched off | Fires on test images | Test accuracy |
|---|---|---|
| none | - | 98.11% |
| **1** | **0%** | **98.11%** |
| **7** | **1.1%, very weakly** | **98.11%** |
| 16 | 100% | 97.78% |
| 15 | 100% | 96.09% |
| 12 | 100% | 95.37% |

Filters 1 and 7 are *dead*. Their weighted sums are almost always negative, so ReLU turns them into
zeros. A zero output also means a zero gradient, so training has little chance to repair them.
Others look redundant: filters 3, 6 and 16 have mostly positive weights and produce almost the same
picture.

The second layer has the same problem. Its filters combine 16 feature maps, so instead of weights
the figure shows the pieces of test images that excite each filter the most. Filters 17, 24 and 25
did not respond to any of the 10,000 test images:

![Image pieces that excite each second-layer filter; filters 17, 24 and 25 are never active](docs/second_layer.png)

**This raises a question: does the network need 16 and 32 filters at all?** Removing a filter from
a trained network is not the same as training without it, so the next step is to train networks
with different numbers and sizes of filters and compare them.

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
