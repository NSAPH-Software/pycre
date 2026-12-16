"""pycre: Python implementation of the Causal Rule Ensemble algorithm."""

from .cre import CRE
from .dataset import dataset_generator

__version__ = "0.0.2"

__all__ = ["CRE", "dataset_generator", "__version__"]
