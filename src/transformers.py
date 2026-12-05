import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class P99Clipper(BaseEstimator, TransformerMixin):
    """
    Acota la cola larga extrema de las distribuciones.
    Aprende los umbrales SOLO en .fit() para evitar Data Leakage.
    """
    def __init__(self, percentile=99.0):
        self.percentile = percentile
        self.upper_bounds_ = None

    def fit(self, X, y=None):
        # Cálculo sobre el conjunto de entrenamiento
        self.upper_bounds_ = np.percentile(X, self.percentile, axis=0)
        return self

    def transform(self, X, y=None):
        # Aplicación del límite
        return np.clip(X, a_min=None, a_max=self.upper_bounds_)
