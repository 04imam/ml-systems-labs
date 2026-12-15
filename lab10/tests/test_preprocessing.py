import numpy as np
import pytest

from app.preprocessing import preprocess


def test_output_shape():
    image = np.zeros((28, 28))
    result = preprocess(image)
    assert result.shape == (1, 1, 28, 28)


def test_output_dtype():
    result = preprocess(np.zeros((28, 28)))
    assert result.dtype == np.float32


def test_normalization():
    image = np.full((28, 28), 0.2860)
    result = preprocess(image)
    assert np.allclose(result, 0, atol=1e-6)


def test_invalid_shape():
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10)))


def test_negative_pixels():
    with pytest.raises(ValueError):
        preprocess(np.full((28, 28), -0.5))


def test_pixels_above_one():
    with pytest.raises(ValueError):
        preprocess(np.full((28, 28), 1.5))


def test_nan_pixels():
    with pytest.raises(ValueError):
        preprocess(np.full((28, 28), np.nan))


def test_non_numeric_pixels():
    with pytest.raises(ValueError):
        preprocess([["invalid"] * 28 for _ in range(28)])
