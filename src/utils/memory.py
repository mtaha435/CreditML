"""Memory optimization utilities for reducing DataFrame footprints.
Downcasts numerical types to their minimum lossless representation.
"""

import numpy as np
import pandas as pd


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Iterate through all columns of a dataframe and downcast numeric types to reduce memory usage.

    Args:
        df: Input pandas DataFrame.
        verbose: Whether to print memory reduction statistics.

    Returns:
        DataFrame with downcasted numeric dtypes.
    """
    start_mem = df.memory_usage().sum() / 1024**2

    for col in df.columns:
        col_type = df[col].dtype

        if col_type != object and not isinstance(col_type, pd.CategoricalDtype):
            c_min = df[col].min()
            c_max = df[col].max()

            if str(col_type)[:3] == "int" or str(col_type)[:4] == "uint":
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif (
                    c_min >= np.iinfo(np.int16).min
                    and c_max <= np.iinfo(np.int16).max
                ):
                    df[col] = df[col].astype(np.int16)
                elif (
                    c_min >= np.iinfo(np.int32).min
                    and c_max <= np.iinfo(np.int32).max
                ):
                    df[col] = df[col].astype(np.int32)
                elif (
                    c_min >= np.iinfo(np.int64).min
                    and c_max <= np.iinfo(np.int64).max
                ):
                    df[col] = df[col].astype(np.int64)
            elif str(col_type)[:5] == "float":
                # Using float32 avoids precision loss common with float16 in ML estimators
                if (
                    c_min >= np.finfo(np.float32).min
                    and c_max <= np.finfo(np.float32).max
                ):
                    df[col] = df[col].astype(np.float32)

    end_mem = df.memory_usage().sum() / 1024**2
    if verbose:
        reduction = 100 * (start_mem - end_mem) / start_mem
        print(
            f"Memory usage decreased from {start_mem:.2f} MB to {end_mem:.2f} MB "
            f"({reduction:.1f}% reduction)"
        )

    return df
