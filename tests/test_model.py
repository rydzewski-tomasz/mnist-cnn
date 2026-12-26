import torch

from mnist_cnn.model import DigitCNN


def test_returns_ten_scores_per_image():
    images = torch.rand(4, 1, 28, 28)

    assert DigitCNN()(images).shape == (4, 10)


def test_parameter_count():
    # 160 (first conv) + 4640 (second conv) + 8010 (linear)
    assert sum(p.numel() for p in DigitCNN().parameters()) == 12_810
