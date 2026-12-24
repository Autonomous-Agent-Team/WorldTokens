"""Minimal offline stand-in for scikit-image.

LIBERO-plus's sensor-noise perturbation imports ``skimage.filters.gaussian``.
scikit-image is unavailable on this offline box, so re-route the one function
LIBERO-plus uses to scipy.ndimage, which ships with the sim environment.
"""
__version__ = "0.0-stub"
