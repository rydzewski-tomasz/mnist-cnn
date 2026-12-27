import torch
from torch import nn

from mnist_cnn.model import DigitCNN, WholeImageNet
from mnist_cnn.study import count_dead_filters


def test_counts_filters_that_never_respond():
    torch.manual_seed(0)
    model = DigitCNN()
    with torch.no_grad():  # weights 0 and a negative bias: ReLU always returns 0
        model.layers[0].weight[:3] = 0
        model.layers[0].bias[:3] = -1

    first_dead, _ = count_dead_filters(model, torch.rand(50, 1, 28, 28))

    assert first_dead == 3


def test_whole_image_network():
    model = WholeImageNet()

    assert model(torch.rand(2, 1, 28, 28)).shape == (2, 10)
    assert sum(p.numel() for p in model.parameters()) == 12_730


def test_single_pixel_filters_give_maps_of_the_usual_size():
    model = nn.Sequential(nn.ZeroPad2d(-1), DigitCNN(first_size=1))

    assert model(torch.rand(2, 1, 28, 28)).shape == (2, 10)
    assert model[1].layers[:1](model[0](torch.rand(2, 1, 28, 28))).shape == (2, 16, 26, 26)
