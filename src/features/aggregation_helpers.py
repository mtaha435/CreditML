"""Helper utilities for standardized aggregations across relational tables using Polars.
"""

from typing import List
import polars as pl


def num_aggregations(
    cols: List[str],
    aggs: List[str] = ["min", "max", "mean", "sum"],
    prefix: str = "",
) -> List[pl.Expr]:
    """Generates a list of Polars aggregation expressions with standardized naming.

    Args:
        cols: Column names to aggregate.
        aggs: List of aggregation operations ("min", "max", "mean", "sum", "std", "count").
        prefix: Optional prefix for generated feature names.

    Returns:
        List of Polars aggregation expressions.
    """
    exprs: List[pl.Expr] = []
    for col in cols:
        for agg in aggs:
            if agg == "min":
                exprs.append(pl.col(col).min().alias(f"{prefix}{col}_MIN"))
            elif agg == "max":
                exprs.append(pl.col(col).max().alias(f"{prefix}{col}_MAX"))
            elif agg == "mean":
                exprs.append(pl.col(col).mean().alias(f"{prefix}{col}_MEAN"))
            elif agg == "sum":
                exprs.append(pl.col(col).sum().alias(f"{prefix}{col}_SUM"))
            elif agg == "std":
                exprs.append(pl.col(col).std().alias(f"{prefix}{col}_STD"))
            elif agg == "count":
                exprs.append(pl.col(col).count().alias(f"{prefix}{col}_COUNT"))
            elif agg == "var":
                exprs.append(pl.col(col).var().alias(f"{prefix}{col}_VAR"))
    return exprs
