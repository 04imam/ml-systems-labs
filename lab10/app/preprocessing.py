import numpy as np

MEAN = 0.2860
STD = 0.3530


def preprocess(image):
    try:
        array = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Image must contain numeric pixel values")

    if array.shape != (28, 28):
        raise ValueError("Image must have shape 28x28")

    if not np.isfinite(array).all():
        raise ValueError("Image contains invalid numeric values")

    if np.any(array < 0) or np.any(array > 1):
        raise ValueError("Pixel values must be between 0 and 1")

    array = (array - MEAN) / STD

    return array.reshape(1, 1, 28, 28).astype(np.float32)
