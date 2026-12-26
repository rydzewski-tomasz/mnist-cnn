import torch

from mnist_cnn.inspection import find_top_patches, trace_signal
from mnist_cnn.model import DigitCNN


def test_votes_and_bias_add_up_to_the_score():
    torch.manual_seed(0)
    model = DigitCNN()

    trace = trace_signal(model, torch.rand(1, 28, 28))

    bias = model.layers[7].bias[trace.prediction]
    torch.testing.assert_close(trace.votes.sum() + bias, trace.scores[trace.prediction])


def test_first_layer_contributions_explain_second_layer_peaks():
    torch.manual_seed(0)
    model = DigitCNN()

    trace = trace_signal(model, torch.rand(1, 28, 28))

    peaks = trace.second_maps.amax(dim=(1, 2))
    explained = torch.relu(trace.first_to_second.sum(dim=1) + model.layers[3].bias)
    torch.testing.assert_close(explained, peaks)


def test_top_patches_shape():
    patches, responses = find_top_patches(DigitCNN(), torch.rand(5, 1, 28, 28), count=3)

    assert patches.shape == (32, 3, 8, 8)
    assert responses.shape == (32,)
