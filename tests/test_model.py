import torch

from mnist_cnn.model import DigitCNN


def test_returns_ten_scores_per_image():
    images = torch.rand(4, 1, 28, 28)

    assert DigitCNN()(images).shape == (4, 10)


def test_parameter_count():
    # 160 (first conv) + 4640 (second conv) + 8010 (linear)
    assert sum(p.numel() for p in DigitCNN().parameters()) == 12_810


def test_number_of_filters_can_be_changed():
    model = DigitCNN(first_filters=4, second_filters=8)

    assert model(torch.rand(2, 1, 28, 28)).shape == (2, 10)
