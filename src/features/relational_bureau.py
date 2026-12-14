"""Two-stage relational aggregation pipeline for bureau.csv and bureau_balance.csv.
Transforms monthly credit bureau records into applicant-level (SK_ID_CURR) behavioral features.
"""

from pathlib import Path
from typing import Optional
import polars as pl

from src.config import BUREAU_BALANCE_PATH, BUREAU_PATH, PRIMARY_ID
from src.features.aggregation_helpers import num_aggregations


def aggregate_bureau_balance(
    bureau_balance_path: Path = BUREAU_BALANCE_PATH,
) -> pl.DataFrame:
    """Stage 1a: Aggregate monthly bureau_balance records to the credit level (SK_ID_BUREAU).

    Home Credit Data Dictionary Status Definition:
      - 'C': Closed
      - 'X': Status unknown
      - '0': No DPD (current / on-time payment)
      - '1': DPD 1-30
      - '2': DPD 31-60
      - '3': DPD 61-90
      - '4': DPD 91-120
      - '5': DPD 120+ (overdue / sold / written off)

    Computes:
      - History duration (min, max, count of months)
      - Exact occurrence counts for each status: STATUS_0, 1, 2, 3, 4, 5, C, X
      - Frequency ratios (how often each status appears): STATUS_0_RATIO, 1_RATIO, etc.
      - Any DPD count and ratio (statuses 1-5)
      - Maximum DPD severity tier reached (0: on-time/closed/unknown, 1..5: DPD tiers)
    """
    print(f"Aggregating {bureau_balance_path.name} to SK_ID_BUREAU...")
    bb = pl.read_csv(bureau_balance_path)

    # 1. DPD Severity Tier (0 = no DPD / closed / unknown, 1..5 = DPD 1-30 up to 120+)
    dpd_tier_expr = (
        pl.when(pl.col("STATUS") == "1").then(1)
        .when(pl.col("STATUS") == "2").then(2)
        .when(pl.col("STATUS") == "3").then(3)
        .when(pl.col("STATUS") == "4").then(4)
        .when(pl.col("STATUS") == "5").then(5)
        .otherwise(0)
        .alias("DPD_SEVERITY_TIER")
    )

    # 2. Binary indicators for all 8 status categories
    status_list = ["0", "1", "2", "3", "4", "5", "C", "X"]
    status_indicator_exprs = [
        (pl.col("STATUS") == s).cast(pl.Int8).alias(f"STATUS_{s}")
        for s in status_list
    ]
    status_indicator_exprs.append(
        pl.col("STATUS").is_in(["1", "2", "3", "4", "5"]).cast(pl.Int8).alias("STATUS_DPD_ANY")
    )

    bb = bb.with_columns([dpd_tier_expr] + status_indicator_exprs)

    # 3. Aggregations: Duration, counts, and frequency ratios
    agg_list: list[pl.Expr] = [
        pl.col("MONTHS_BALANCE").min().alias("BB_MONTHS_MIN"),
        pl.col("MONTHS_BALANCE").max().alias("BB_MONTHS_MAX"),
        pl.col("MONTHS_BALANCE").count().alias("BB_MONTHS_COUNT"),
        pl.col("DPD_SEVERITY_TIER").max().alias("BB_DPD_SEVERITY_MAX"),
    ]

    # Sum of counts and frequency ratio for every status
    for s in status_list:
        agg_list.append(pl.col(f"STATUS_{s}").sum().alias(f"BB_STATUS_{s}_SUM"))
        agg_list.append((pl.col(f"STATUS_{s}").sum() / pl.col("MONTHS_BALANCE").count()).alias(f"BB_STATUS_{s}_RATIO"))

    # Any DPD summary
    agg_list.append(pl.col("STATUS_DPD_ANY").sum().alias("BB_STATUS_DPD_ANY_SUM"))
    agg_list.append((pl.col("STATUS_DPD_ANY").sum() / pl.col("MONTHS_BALANCE").count()).alias(f"BB_STATUS_DPD_ANY_RATIO"))

    agg_bb = bb.group_by("SK_ID_BUREAU").agg(agg_list)
    print(f"Aggregated {len(agg_bb):,} unique credit lines from bureau_balance with all 8 status frequencies.")
    return agg_bb


def aggregate_bureau(
    bureau_path: Path = BUREAU_PATH,
    bureau_balance_agg: Optional[pl.DataFrame] = None,
) -> pl.DataFrame:
    """Stage 1b: Aggregate bureau loans (with joined bureau_balance indicators)

    to the applicant level (SK_ID_CURR).
    """
    print(f"Loading {bureau_path.name}...")
    bureau = pl.read_csv(bureau_path)

    if bureau_balance_agg is not None:
        print("Joining aggregated bureau_balance records into bureau...")
        bureau = bureau.join(bureau_balance_agg, on="SK_ID_BUREAU", how="left")

    print(f"Aggregating {len(bureau):,} bureau loans to {PRIMARY_ID}...")

    # Safely cast numeric columns to Float64
    cast_cols = [
        "DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT",
        "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE", "AMT_ANNUITY", "DAYS_CREDIT_UPDATE"
    ]
    bureau = bureau.with_columns([
        pl.col(c).cast(pl.Float64, strict=False) for c in cast_cols if c in bureau.columns
    ])

    # Status flags
    bureau = bureau.with_columns(
        (pl.col("CREDIT_ACTIVE") == "Active").cast(pl.Int8).alias("IS_ACTIVE"),
        (pl.col("CREDIT_ACTIVE") == "Closed").cast(pl.Int8).alias("IS_CLOSED"),
        (pl.col("CREDIT_DAY_OVERDUE") > 0).cast(pl.Int8).alias("HAS_OVERDUE"),
        # Total debt ratio on the individual loan level
        (pl.col("AMT_CREDIT_SUM_DEBT") / (pl.col("AMT_CREDIT_SUM") + 1.0)).alias("DEBT_CREDIT_RATIO"),
    )

    numeric_cols = [
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "DAYS_CREDIT_ENDDATE",
        "DAYS_ENDDATE_FACT",
        "AMT_CREDIT_MAX_OVERDUE",
        "CNT_CREDIT_PROLONG",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT",
        "AMT_CREDIT_SUM_OVERDUE",
        "AMT_ANNUITY",
        "DAYS_CREDIT_UPDATE",
        "DEBT_CREDIT_RATIO",
    ]

    agg_exprs = num_aggregations(numeric_cols, aggs=["min", "max", "mean", "sum"], prefix="BUREAU_")

    # Domain aggregations
    agg_exprs.extend([
        pl.col("SK_ID_BUREAU").count().alias("BUREAU_LOAN_COUNT"),
        pl.col("IS_ACTIVE").sum().alias("BUREAU_ACTIVE_COUNT"),
        pl.col("IS_CLOSED").sum().alias("BUREAU_CLOSED_COUNT"),
        (pl.col("IS_ACTIVE").sum() / (pl.col("IS_CLOSED").sum() + 1.0)).alias("BUREAU_ACTIVE_CLOSED_RATIO"),
        pl.col("HAS_OVERDUE").sum().alias("BUREAU_OVERDUE_LOANS_COUNT"),
    ])

    # If bureau_balance features are present, aggregate all 8 status frequencies to applicant level
    if bureau_balance_agg is not None:
        status_keys = ["0", "1", "2", "3", "4", "5", "C", "X", "DPD_ANY"]
        bb_ratio_cols = [f"BB_STATUS_{s}_RATIO" for s in status_keys]
        bb_count_cols = [f"BB_STATUS_{s}_SUM" for s in status_keys]

        # Frequencies: mean and max across borrower's past bureau loans
        agg_exprs.extend(num_aggregations(bb_ratio_cols, aggs=["mean", "max"], prefix="BUREAU_"))
        # Counts: sum and max across borrower's past bureau loans
        agg_exprs.extend(num_aggregations(bb_count_cols, aggs=["sum", "max"], prefix="BUREAU_"))
        # Months observed and highest DPD severity ever reached
        agg_exprs.extend(num_aggregations(["BB_MONTHS_COUNT", "BB_DPD_SEVERITY_MAX"], aggs=["mean", "max"], prefix="BUREAU_"))

    agg_bureau = bureau.group_by(PRIMARY_ID).agg(agg_exprs)
    print(f"Created {len(agg_bureau.columns) - 1} bureau features for {len(agg_bureau):,} applicants.")
    return agg_bureau


def run_bureau_pipeline() -> pl.DataFrame:
    """Executes the full two-stage bureau aggregation pipeline."""
    bb_agg = aggregate_bureau_balance()
    bureau_agg = aggregate_bureau(bureau_balance_agg=bb_agg)
    return bureau_agg


if __name__ == "__main__":
    bureau_features = run_bureau_pipeline()
    output_path = Path("data/processed/bureau_features.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bureau_features.write_parquet(output_path)
    print(f"Successfully saved bureau features to {output_path}")
