import runpy
from pathlib import Path
import pandas as pd
import numpy as np


def test_example():
    runpy.run_path(str(Path(__file__).with_name("example.py")))


def test_cross_fitting():
    from sklearn.preprocessing import TargetEncoder
    from encoder import CatTargetEncoder

    X = pd.DataFrame({"c": list("aabbcc") * 4})
    y = np.array([0, 1, 1, 0, 1, 0] * 4)
    est = CatTargetEncoder(TargetEncoder(cv=3, random_state=8), ["c"], False)
    actual = est.fit_transform(X, y)
    expected = TargetEncoder(cv=3, random_state=8).fit_transform(X, y)
    np.testing.assert_allclose(actual, expected)
    assert not np.allclose(actual, est.transform(X))
