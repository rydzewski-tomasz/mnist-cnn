import pytest

from mnist_cnn.plots import moving_average


def test_moving_average_uses_only_available_values_at_the_start():
    assert moving_average([2.0, 4.0, 6.0, 8.0], window=2) == pytest.approx([2.0, 3.0, 5.0, 7.0])
