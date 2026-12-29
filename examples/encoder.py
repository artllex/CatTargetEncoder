# Authors: Arkadiusz Pajda
# License: BSD 3 clause

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CatTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, encoder: TransformerMixin, columns: list, verbose: bool = True):
        """
        Transformer opakowujący encoder.

        Args:
            encoder: Obiekt transformera (np. TargetEncoder)
            posiadający metody fit oraz transform.
            columns (list): Lista nazw kolumn,
            które mają zostać przekształcone.
        """
        self.encoder = encoder
        self.columns = columns
        self.verbose = verbose

    def fit(self, X, y=None):
        if self.verbose:
            print("Dopasowanie transformera CatTargetEncoder.")
        self.encoder.fit(X, y)
        return self

    def transform(self, X, y=None):
        transformed_array = self.encoder.transform(X)
        return pd.DataFrame(transformed_array, columns=self.columns, index=X.index)

    def fit_transform(self, X, y=None, **fit_params):
        # Preserve internal cross-fitting when the underlying encoder offers it.
        if not hasattr(self.encoder, "fit_transform"):
            return self.fit(X, y).transform(X)
        values = self.encoder.fit_transform(X, y, **fit_params)
        return pd.DataFrame(values, columns=self.columns, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.columns
