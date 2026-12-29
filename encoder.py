# Authors: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CatTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(
            self, 
            encoder: TransformerMixin, 
            columns: list, 
            verbose: bool=True
            ):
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
        return pd.DataFrame(transformed_array, 
                            columns=self.columns, 
                            index=X.index)
    
    def get_feature_names_out(self, input_features=None):
        return self.columns


 # Przykłady użycia:
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from category_encoders import TargetEncoder
    from data_classes.encoder import CatTargetEncoder

    np.random.seed(42)
    
    # Generowanie przykładowych danych
    data = pd.DataFrame({
        'color': np.random.choice(['red', 'blue', 'green'], size=100),
        'size': np.random.choice(['S', 'M', 'L'], size=100),
        'target': np.random.randint(0, 2, size=100)
    })
    
    print("Przykładowy DataFrame:")
    print(data.head())
    
    # Przygotowanie danych wejściowych (X) oraz zmiennej celu (y)
    X = data.drop('target', axis=1)
    y = data['target']
    
    # Inicjalizacja TargetEncoder z pakietu category_encoders
    target_enc = TargetEncoder()
    
    # Inicjalizacja transformera CatTargetEncoder
    cat_target_enc = CatTargetEncoder(
        encoder=target_enc, 
        columns=['color'],
        verbose=True
    )
    
    # Dopasowanie i transformacja danych
    X_transformed = cat_target_enc.fit_transform(X, y)
    
    print("\nDane po transformacji (pierwsze 5 wierszy):")
    print(X_transformed.head())