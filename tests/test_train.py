import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mnist_cnn.model import DigitCNN
from mnist_cnn.train import evaluate, fit, train_one_epoch


@pytest.fixture
def loader() -> DataLoader:
    """One batch of 20 random images with labels 0-9, no MNIST download needed."""
    torch.manual_seed(0)
    images = torch.rand(20, 1, 28, 28)
    labels = torch.arange(20) % 10
    return DataLoader(TensorDataset(images, labels), batch_size=20)


def test_can_memorize_one_batch(loader):
    # A working training loop must be able to learn a tiny dataset by heart.
    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    history = fit(model, loader, loader, nn.CrossEntropyLoss(), optimizer, epochs=100)

    assert history.batch_losses[-1] < 0.1
    assert history.accuracies[-1] == 1.0
    assert len(history.batch_losses) == 100
    assert len(history.accuracies) == 101  # one more: measured before training


def test_gradients_do_not_leak_between_batches(loader):
    # With learning rate 0 the weights never change, so the same batch must give
    # the same gradient every time. Without zero_grad it would keep growing.
    model = DigitCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer)
    first = model.layers[0].weight.grad.clone()
    train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer)
    second = model.layers[0].weight.grad

    torch.testing.assert_close(first, second)


def test_evaluate_returns_fraction_of_correct_answers():
    # nn.Identity returns its input, so these rows act as ready-made scores.
    scores = torch.tensor([[0.1, 4.0, 1.2], [3.5, 0.2, 0.9], [0.3, 2.1, 1.8]])  # says 1, 0, 1
    labels = torch.tensor([1, 0, 2])

    # Uneven batches (2 and 1) check that images are counted, not batches averaged.
    accuracy = evaluate(nn.Identity(), DataLoader(TensorDataset(scores, labels), batch_size=2))

    assert accuracy == pytest.approx(2 / 3)
