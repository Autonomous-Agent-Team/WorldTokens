"""Minimal offline stand-in for ``skimage.filters``."""
import numpy as np
from scipy.ndimage import gaussian_filter as _gaussian_filter


def gaussian(image, sigma=1.0, output=None, mode="nearest", cval=0.0,
             preserve_range=False, truncate=4.0, *, multichannel=None,
             channel_axis=None):
    """scipy-backed replacement for ``skimage.filters.gaussian``.

    Signature-compatible for the subset LIBERO-plus uses (``gaussian(img,
    sigma=..., channel_axis=-1)``). Applies the Gaussian per channel when
    ``channel_axis`` is given.
    """
    image = np.asarray(image, dtype=np.float32)
    if channel_axis is None:
        result = _gaussian_filter(image, sigma, mode=mode, cval=cval, truncate=truncate)
    else:
        n_channels = image.shape[channel_axis]
        moved = np.moveaxis(image, channel_axis, -1)
        result = np.stack(
            [
                _gaussian_filter(moved[..., i], sigma, mode=mode, cval=cval, truncate=truncate)
                for i in range(n_channels)
            ],
            axis=-1,
        )
        result = np.moveaxis(result, -1, channel_axis)
    if output is not None:
        output[...] = result
        return output
    return result
