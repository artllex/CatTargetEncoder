# CatTargetEncoder

Keep the original row index and column labels when a target encoder returns an array.

## How to use it

A small wrapper around a supplied encoder. The original wrapper supplied fit and transform. This standalone version also delegates to its fit_transform method so scikit-learn TargetEncoder can cross-fit. Only pass the columns you want encoded. The supplied names label the output and do not select columns.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment. All inputs are synthetic.

```sh
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```

The example trains on three groups and checks that an unseen group receives the global training mean. A second test compares training values against scikit-learn directly.

[Implementation](encoder.py) · [Example](example.py) · [Tests](test_transformer.py)

## Scope

Standalone research code adapted from a larger Python workflow. The tests cover the cases above. The implementation retains the original Polish technical notes.

Arkadiusz Pajda · BSD-3-Clause
