"""Conversion of results to pandas, keeping their types exact."""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    import pandas as pd


def to_pandas(frame: pl.DataFrame) -> pd.DataFrame:
    """Convert a result to a pandas DataFrame without losing precision.

    Columns become pyarrow-backed pandas types: nullable integers stay
    integers (``int64[pyarrow]``) and dates stay dates. polars' own
    ``frame.to_pandas()`` turns an integer column with nulls into floats,
    which rounds values above 2**53 and makes share counts fractional.

    Needs ``pip install "argdex[pandas]"``.
    """
    missing = [m for m in ("pandas", "pyarrow") if importlib.util.find_spec(m) is None]
    if missing:
        raise ImportError(f'argdex.to_pandas needs {" and ".join(missing)}: pip install "argdex[pandas]"')
    return frame.to_pandas(use_pyarrow_extension_array=True)
