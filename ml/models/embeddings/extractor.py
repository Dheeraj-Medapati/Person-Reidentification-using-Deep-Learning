"""
Generic extractor interface for person re-identification embeddings.

Provides a common base class (BaseExtractor) and a convenience factory
that returns the best available extractor for the current environment.

In practice the project uses ReIDExtractor (OSNet-x1.0, 512-dim) for all
person-level embedding extraction.  This module exists as a clean contract
so other code can depend on the interface rather than a concrete class.
"""

from __future__ import annotations

import abc
import numpy as np


class BaseExtractor(abc.ABC):
    """
    Abstract base class for person-embedding extractors.

    Subclasses must implement :meth:`extract` which accepts a BGR numpy
    array and returns a 1-D L2-normalised float32 vector (or None on
    failure).
    """

    @property
    @abc.abstractmethod
    def feature_dim(self) -> int:
        """Dimensionality of the output embedding vector."""

    @abc.abstractmethod
    def extract(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """
        Extract a feature embedding from a cropped person image.

        Args:
            image_bgr: H×W×3 BGR uint8 numpy array (OpenCV format).

        Returns:
            1-D float32 numpy array of shape (feature_dim,), L2-normalised,
            or None if extraction fails.
        """


def get_default_extractor() -> "BaseExtractor":
    """
    Return the default (best available) person extractor.

    Currently returns :class:`~ml.inference.reid_inference.ReIDExtractor`
    (OSNet-x1.0, 512-dim, MSMT17 pretrained).
    """
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
    from ml.inference.reid_inference import ReIDExtractor
    return ReIDExtractor()
