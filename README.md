# mnist-cnn

A small convolutional neural network (CNN) that recognizes handwritten digits from the
[MNIST](https://en.wikipedia.org/wiki/MNIST_database) dataset, written from scratch in PyTorch.

The goal is not a state-of-the-art score but a clear, readable training loop that shows every
moving part of supervised deep learning: data loading, the model, the loss, backpropagation,
the optimizer, and evaluation. It runs on a CPU in a few minutes.

**Result: 99.18% accuracy on the test set** (82 mistakes in 10,000 images) after 8 epochs, about
4 minutes of training on a laptop CPU. See [the final network](#the-final-network).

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

Train the network for 3 epochs (under a minute on a laptop CPU, about 98% test accuracy) and save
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

Train the final network, which combines the best settings from the studies below, and draw its
mistakes (`outputs/mistakes.png`):

```bash
uv run python scripts/train_final.py
uv run python scripts/show_mistakes.py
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
a trained network is not the same as training without it, so the next section compares networks
trained from scratch with different numbers of filters.

## Study: how many filters are needed?

```bash
uv run python scripts/study_filter_counts.py  # 80 training runs, about 40 minutes
uv run python scripts/measure_speed.py
```

Eight networks, each trained 10 times from different random weights (3 epochs, 50,000 training
images). "16 + 32" means 16 filters in the first layer and 32 in the second. Accuracy is measured on
10,000 validation images held out from the training set, and spread is the standard deviation
between runs:

| Filters | Parameters | Mean accuracy | Spread | Min - max | Dead filters (mean) | One epoch | One image |
|---|---|---|---|---|---|---|---|
| 16 + 8 | 3,330 | 96.97% | 0.27% | 96.57 - 97.39% | 0.9 + 0.3 | 11 s | 0.12 ms |
| 4 + 32 | 9,234 | 97.60% | 0.19% | 97.24 - 97.84% | 0.1 + 1.1 | 9 s | 0.11 ms |
| 16 + 16 | 6,490 | 97.75% | 0.17% | 97.51 - 97.97% | 1.0 + 1.1 | 10 s | 0.14 ms |
| 8 + 32 | 10,426 | 97.87% | 0.11% | 97.70 - 98.04% | 0.3 + 1.5 | 8 s | 0.11 ms |
| 16 + 32 (baseline) | 12,810 | 98.11% | 0.22% | 97.69 - 98.38% | 0.6 + 2.6 | 10 s | 0.12 ms |
| 32 + 32 | 17,578 | 98.32% | 0.11% | 98.10 - 98.52% | 0.5 + 4.6 | 15 s | 0.15 ms |
| 16 + 64 | 25,450 | 98.34% | 0.13% | 98.15 - 98.50% | 0.7 + 4.1 | 13 s | 0.13 ms |
| **32 + 64** | 34,826 | **98.60%** | 0.12% | 98.37 - 98.71% | 0.5 + 7.9 | 19 s | 0.17 ms |

Times come from a laptop CPU that was also doing other work. They are approximate: differences of
1-3 seconds between the smaller networks are noise.

**What the results say:**

- **The baseline is not too big.** Every doubling of either layer improved the accuracy, up to the
  largest network tested, so the best size may lie even further.
- **Gains from both layers add up.** Doubling the first layer gives +0.21 points, doubling the
  second +0.23, and doubling both +0.49. That is about a quarter fewer mistakes: 140 instead of 189
  per 10,000 images.
- **The second layer matters more when it is small.** Cutting it to 8 filters costs 1.14 points,
  while cutting the first layer to 8 costs only 0.24.
- **Dead filters are waste, not a sign of a network that is too large.** The best network has the
  most of them, on average 8 of 64 in the second layer.
- **The price is paid in training.** The largest network needs almost twice as long per epoch as
  the baseline. Classifying one image takes a fraction of a millisecond in every variant.
- **Parameters do not determine the time.** 32 + 32 has fewer parameters than 16 + 64 but trains
  no faster, because first-layer filters are applied in 676 places of the image and second-layer
  filters in only 121.
- **One run is not enough.** The same baseline network scored anywhere from 97.69% to 98.38%
  depending on the random start, which is more than most of the differences in the table.

## Study: how large should the filters be?

```bash
uv run python scripts/study_filter_sizes.py  # 70 training runs, about 40 minutes
```

The setup is the same as above, with 10 runs per network, but now the number of filters stays at
16 + 32 and their size changes. Larger filters get a frame of zeros around their input, so the
feature maps keep their size and only the area seen by a filter differs.

Two extremes are included. A 1x1 filter sees a single pixel without its neighbors. A filter as large
as the whole image fits in only one place, so it is the same as a neuron connected to all pixels:
that network (784 pixels, 16 neurons, 10 scores) has no convolutions at all.

| Filter sizes | Parameters | Mean accuracy | Spread | Min - max | Mistakes per 10,000 | Dead filters (mean) | One epoch |
|---|---|---|---|---|---|---|---|
| whole image | 12,730 | 92.72% | 0.32% | 92.28 - 93.36% | 728 | 0.1 | 6 s |
| 1x1 + 3x3 | 12,682 | 97.00% | 0.31% | 96.37 - 97.48% | 300 | 6.2 + 10.1 | 12 s |
| 3x3 + 3x3 (baseline) | 12,810 | 98.11% | 0.22% | 97.69 - 98.38% | 189 | 0.6 + 2.6 | 12 s |
| 3x3 + 5x5 | 21,002 | 98.30% | 0.15% | 98.03 - 98.47% | 170 | 0.7 + 2.0 | 14 s |
| 7x7 + 3x3 | 13,450 | 98.31% | 0.13% | 98.09 - 98.53% | 169 | 0.0 + 1.2 | 13 s |
| 5x5 + 3x3 | 13,066 | 98.34% | 0.16% | 98.02 - 98.52% | 166 | 0.0 + 1.1 | 12 s |
| **5x5 + 5x5** | 21,258 | **98.47%** | 0.18% | 98.11 - 98.70% | 153 | 0.0 + 0.5 | 14 s |

**What the results say:**

- **Convolution matters more than any other choice here.** With almost the same number of
  parameters, the network that looks at the whole image at once makes nearly four times as many
  mistakes as the baseline. A small filter learns a stroke once and finds it anywhere, while
  a neuron connected to all pixels has to learn it separately for every position.
- **Neighboring pixels matter.** With 1x1 filters the first layer cannot detect edges, and the
  accuracy drops by 1.1 points. On average 6 of its 16 filters are dead, probably because pixels are
  never negative: a filter whose only weight is negative needs a positive bias to respond at all.
- **5x5 filters in the first layer are the best deal.** They add 0.23 points for only 256 more
  parameters. Doubling the number of first-layer filters gave a similar gain for 4,768.
- **7x7 brings nothing more than 5x5.** Strokes are 2-3 pixels wide, so a 5x5 window probably
  already covers a stroke with the background on both sides.
- **Larger filters in the second layer are expensive.** They read 16 feature maps instead of one
  image, so a similar gain (0.19 points) costs 8,192 parameters.
- **The winner is not certain.** 5x5 + 5x5 beats 5x5 + 3x3 by 0.13 points, while the uncertainty of
  that difference is about 0.08.

Apart from the final network below, this README uses 16 + 32 filters of size 3x3: such a network is
easier to look inside, and 98% is enough for that purpose.

## The final network

The last step combines the best settings from both studies: 32 + 64 filters of size 5x5 (68,106
parameters). One question remained: how long to train it?

```bash
uv run python scripts/choose_epochs.py
```

Mean of 3 runs on the validation set (selected epochs):

| Epoch | Training loss | Validation accuracy |
|---|---|---|
| 1 | 0.178 | 98.10% |
| 2 | 0.052 | 98.50% |
| 3 | 0.037 | 98.62% |
| 4 | 0.028 | 98.93% |
| 6 | 0.017 | 98.90% |
| 8 | 0.012 | 98.98% |
| 10 | 0.009 | 98.91% |
| 12 | 0.007 | 99.04% |
| 15 | 0.005 | 99.07% |

From epoch 8 on, the accuracy only moves up and down between 98.8% and 99.1%, although the training
loss keeps falling: the network learns the training images better, but not new digits. So the final
network was trained for 8 epochs, this time on all 60,000 training images, and measured **once** on
the test set:

| | Baseline | Final network |
|---|---|---|
| Filters | 16 + 32, 3x3 | 32 + 64, 5x5 |
| Parameters | 12,810 | 68,106 |
| Epochs | 3 | 8 |
| Test accuracy | 98.11% | **99.18%** |
| Mistakes in 10,000 images | 189 | **82** |

All settings were chosen on the validation set, never on the test set, so this is an honest estimate
for digits the network has not seen. With 10,000 images, chance alone can move it by about 0.1
points.

These are all 82 mistakes, the most confident ones first ("6 → 1" is a 6 taken for a 1):

![All 82 misclassified test digits](docs/mistakes.png)

Some are hard to read even for a person, others are clear and simply missed. The most common
confusions are 5 taken for 3 (7 times), 9 for 4 and 6 for 5 (6 times each). In 13 cases the network
was more than 99% sure.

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
