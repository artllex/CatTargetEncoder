import numpy as np
import pandas as pd
from encoder import CatTargetEncoder

from sklearn.preprocessing import TargetEncoder

X = pd.DataFrame({"group": list("aabbcc") * 5}, index=range(100, 130))
y = np.tile([0, 1, 1, 1, 0, 0], 5)
model = CatTargetEncoder(TargetEncoder(cv=3, random_state=42), ["group"], verbose=False)
out = model.fit_transform(X, y)
assert out.index.equals(X.index) and out.shape == X.shape
unseen = model.transform(pd.DataFrame({"group": ["unknown"]}))
assert np.isclose(unseen.iloc[0, 0], y.mean())
print(out.head(), unseen)
