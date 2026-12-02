"""wspml — AutoML by weight-space programming: an LLM designs a small MLP and writes its weights by hand."""

from .estimators import WSPClassifier, WSPRegressor
from .net import MLP

__all__ = ["WSPClassifier", "WSPRegressor", "MLP"]
__version__ = "0.1.0"
