"""Two-stage relational aggregation pipeline for previous_application.csv and its nested tables:
- POS_CASH_balance.csv
- credit_card_balance.csv
- installments_payments.csv

Transforms transactional repayment records into applicant-level (SK_ID_CURR) features.
"""

from pathlib import Path
from typing import Optional
import polars as pl

from src.config import (
    CREDIT_CARD_BALANCE_PATH,
    INSTALLMENTS_PAYMENTS_PATH,
    POS_CASH_BALANCE_PATH,
    PREVIOUS_APPLICATION_PATH,
    PRIMARY_ID,
)
from src.features.aggregation_helpers import num_aggregations


def aggregate_pos_cash(pos_path: Path = POS_CASH_BALANCE_PATH) -> pl.DataFrame:
    """Stage 2a: Aggregate POS_CASH_balance records by previous contract (SK_ID_PREV)."""
    print(f"Aggregating {pos_path.name} to SK_ID_PREV...")
    pos = pl.read_csv(pos_path)

    pos = pos.with_columns([
        pl.col("SK_DPD").cast(pl.Float64, strict=False),
        pl.col("SK_DPD_DEF").cast(pl.Float64, strict=False),
        pl.col("CNT_INSTALMENT").cast(pl.Float64, strict=False),
        pl.col("CNT_INSTALMENT_FUTURE").cast(pl.Float64, strict=False),
        (pl.col("SK_DPD") > 0).cast(pl.Int8).alias("IS_DPD"),
        (pl.col("NAME_CONTRACT_STATUS") == "Completed").cast(pl.Int8).alias("IS_COMPLETED"),
    ])

    agg_pos = pos.group_by("SK_ID_PREV").agg([
        pl.col("MONTHS_BALANCE").count().alias("POS_MONTHS_COUNT"),
        pl.col("MONTHS_BALANCE").min().alias("POS_MONTHS_MIN"),
        pl.col("SK_DPD").max().alias("POS_SK_DPD_MAX"),
        pl.col("SK_DPD").mean().alias("POS_SK_DPD_MEAN"),
        pl.col("SK_DPD_DEF").max().alias("POS_SK_DPD_DEF_MAX"),
        pl.col("IS_DPD").sum().alias("POS_LATE_PAYMENT_COUNT"),
        pl.col("IS_COMPLETED").max().alias("POS_COMPLETED_FLAG"),
        pl.col("CNT_INSTALMENT_FUTURE").min().alias("POS_REMAINING_INSTALMENTS_MIN"),
    ])

    print(f"Aggregated {len(agg_pos):,} unique contracts from POS_CASH_balance.")
    return agg_pos


def aggregate_credit_card(cc_path: Path = CREDIT_CARD_BALANCE_PATH) -> pl.DataFrame:
    """Stage 2b: Aggregate credit_card_balance records by previous contract (SK_ID_PREV)."""
    print(f"Aggregating {cc_path.name} to SK_ID_PREV...")
    cc = pl.read_csv(cc_path)

    cc_num_cols = [
        "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_ATM_CURRENT",
        "AMT_DRAWINGS_CURRENT", "AMT_DRAWINGS_POS_CURRENT", "AMT_INST_MIN_REGULARITY",
        "AMT_PAYMENT_CURRENT", "AMT_PAYMENT_TOTAL_CURRENT", "SK_DPD"
    ]
    cc = cc.with_columns([
        pl.col(c).cast(pl.Float64, strict=False) for c in cc_num_cols if c in cc.columns
    ])

    # Utilization ratio and shortfall
    cc = cc.with_columns(
        (pl.col("AMT_BALANCE") / (pl.col("AMT_CREDIT_LIMIT_ACTUAL") + 1.0)).alias("CC_UTILIZATION"),
        (pl.col("AMT_DRAWINGS_CURRENT") > 0).cast(pl.Int8).alias("IS_DRAWING_MONTH"),
        (pl.col("AMT_INST_MIN_REGULARITY") - pl.col("AMT_PAYMENT_CURRENT")).clip(0, None).alias("CC_PAYMENT_SHORTFALL"),
        (pl.col("SK_DPD") > 0).cast(pl.Int8).alias("CC_IS_DPD"),
    )

    agg_cc = cc.group_by("SK_ID_PREV").agg([
        pl.col("MONTHS_BALANCE").count().alias("CC_MONTHS_COUNT"),
        pl.col("CC_UTILIZATION").max().alias("CC_UTILIZATION_MAX"),
        pl.col("CC_UTILIZATION").mean().alias("CC_UTILIZATION_MEAN"),
        pl.col("AMT_BALANCE").max().alias("CC_AMT_BALANCE_MAX"),
        pl.col("AMT_BALANCE").mean().alias("CC_AMT_BALANCE_MEAN"),
        pl.col("AMT_CREDIT_LIMIT_ACTUAL").max().alias("CC_LIMIT_MAX"),
        pl.col("AMT_DRAWINGS_CURRENT").sum().alias("CC_DRAWINGS_TOTAL_SUM"),
        pl.col("AMT_DRAWINGS_ATM_CURRENT").sum().alias("CC_DRAWINGS_ATM_SUM"),
        pl.col("AMT_DRAWINGS_POS_CURRENT").sum().alias("CC_DRAWINGS_POS_SUM"),
        pl.col("IS_DRAWING_MONTH").sum().alias("CC_DRAWING_MONTHS_COUNT"),
        pl.col("CC_PAYMENT_SHORTFALL").sum().alias("CC_SHORTFALL_SUM"),
        pl.col("SK_DPD").max().alias("CC_SK_DPD_MAX"),
    ])

    print(f"Aggregated {len(agg_cc):,} unique credit card contracts.")
    return agg_cc


def aggregate_installments(inst_path: Path = INSTALLMENTS_PAYMENTS_PATH) -> pl.DataFrame:
    """Stage 2c: Aggregate installments_payments records by previous contract (SK_ID_PREV)."""
    print(f"Aggregating {inst_path.name} to SK_ID_PREV...")
    inst = pl.read_csv(inst_path)

    inst = inst.with_columns([
        pl.col("AMT_INSTALMENT").cast(pl.Float64, strict=False),
        pl.col("AMT_PAYMENT").cast(pl.Float64, strict=False),
        pl.col("DAYS_INSTALMENT").cast(pl.Float64, strict=False),
        pl.col("DAYS_ENTRY_PAYMENT").cast(pl.Float64, strict=False),
    ])

    # Calculate payment shortfall and delay in days
    inst = inst.with_columns(
        (pl.col("AMT_INSTALMENT") - pl.col("AMT_PAYMENT")).clip(0, None).alias("SHORTFALL_AMT"),
        (pl.col("AMT_PAYMENT") < pl.col("AMT_INSTALMENT")).cast(pl.Int8).alias("IS_UNDERPAID"),
        (pl.col("DAYS_ENTRY_PAYMENT") - pl.col("DAYS_INSTALMENT")).alias("DAYS_DELAY"),
        (pl.col("DAYS_ENTRY_PAYMENT") > pl.col("DAYS_INSTALMENT")).cast(pl.Int8).alias("IS_LATE"),
    )

    agg_inst = inst.group_by("SK_ID_PREV").agg([
        pl.col("NUM_INSTALMENT_NUMBER").count().alias("INST_COUNT"),
        pl.col("SHORTFALL_AMT").sum().alias("INST_SHORTFALL_SUM"),
        pl.col("SHORTFALL_AMT").max().alias("INST_SHORTFALL_MAX"),
        pl.col("IS_UNDERPAID").sum().alias("INST_UNDERPAID_COUNT"),
        pl.col("DAYS_DELAY").max().alias("INST_DAYS_DELAY_MAX"),
        pl.col("DAYS_DELAY").mean().alias("INST_DAYS_DELAY_MEAN"),
        pl.col("IS_LATE").sum().alias("INST_LATE_COUNT"),
        (pl.col("IS_LATE").sum() / pl.col("NUM_INSTALMENT_NUMBER").count()).alias("INST_LATE_RATIO"),
        pl.col("AMT_INSTALMENT").sum().alias("INST_AMT_INSTALMENT_SUM"),
        pl.col("AMT_PAYMENT").sum().alias("INST_AMT_PAYMENT_SUM"),
        (pl.col("AMT_PAYMENT").sum() / (pl.col("AMT_INSTALMENT").sum() + 1.0)).alias("INST_PAYMENT_RATE"),
    ])

    print(f"Aggregated {len(agg_inst):,} unique contracts from installments_payments.")
    return agg_inst


def aggregate_previous_applications(
    prev_path: Path = PREVIOUS_APPLICATION_PATH,
    pos_agg: Optional[pl.DataFrame] = None,
    cc_agg: Optional[pl.DataFrame] = None,
    inst_agg: Optional[pl.DataFrame] = None,
) -> pl.DataFrame:
    """Stage 2d: Join POS, credit card, and installment aggregates into previous_application

    and roll up all metrics to the applicant level (SK_ID_CURR).
    """
    print(f"Loading {prev_path.name}...")
    prev = pl.read_csv(prev_path)

    # Safely cast previous application numeric columns
    prev_num_cols = [
        "AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT",
        "AMT_GOODS_PRICE", "RATE_DOWN_PAYMENT", "DAYS_DECISION", "CNT_PAYMENT"
    ]
    prev = prev.with_columns([
        pl.col(c).cast(pl.Float64, strict=False) for c in prev_num_cols if c in prev.columns
    ])

    # Join secondary aggregates
    if pos_agg is not None:
        print("Joining POS aggregates...")
        prev = prev.join(pos_agg, on="SK_ID_PREV", how="left")
    if cc_agg is not None:
        print("Joining Credit Card aggregates...")
        prev = prev.join(cc_agg, on="SK_ID_PREV", how="left")
    if inst_agg is not None:
        print("Joining Installments aggregates...")
        prev = prev.join(inst_agg, on="SK_ID_PREV", how="left")

    print(f"Rolling up {len(prev):,} previous applications to {PRIMARY_ID}...")

    # Contract status and approval ratios
    prev = prev.with_columns(
        (pl.col("NAME_CONTRACT_STATUS") == "Approved").cast(pl.Int8).alias("IS_APPROVED"),
        (pl.col("NAME_CONTRACT_STATUS") == "Refused").cast(pl.Int8).alias("IS_REFUSED"),
        (pl.col("NAME_CONTRACT_STATUS") == "Canceled").cast(pl.Int8).alias("IS_CANCELED"),
        (pl.col("AMT_APPLICATION") / (pl.col("AMT_CREDIT") + 1.0)).alias("APP_CREDIT_RATIO"),
        (pl.col("AMT_CREDIT") - pl.col("AMT_APPLICATION")).alias("CREDIT_GAP"),
    )

    numeric_cols = [
        "AMT_ANNUITY",
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "AMT_DOWN_PAYMENT",
        "AMT_GOODS_PRICE",
        "RATE_DOWN_PAYMENT",
        "DAYS_DECISION",
        "CNT_PAYMENT",
        "APP_CREDIT_RATIO",
        "CREDIT_GAP",
    ]

    agg_exprs = num_aggregations(numeric_cols, aggs=["min", "max", "mean", "sum"], prefix="PREV_")

    # Contract counts and domain ratios
    agg_exprs.extend([
        pl.col("SK_ID_PREV").count().alias("PREV_TOTAL_LOANS_COUNT"),
        pl.col("IS_APPROVED").sum().alias("PREV_APPROVED_COUNT"),
        pl.col("IS_REFUSED").sum().alias("PREV_REFUSED_COUNT"),
        pl.col("IS_CANCELED").sum().alias("PREV_CANCELED_COUNT"),
        (pl.col("IS_APPROVED").sum() / (pl.col("SK_ID_PREV").count() + 1e-5)).alias("PREV_APPROVAL_RATIO"),
        (pl.col("IS_REFUSED").sum() / (pl.col("SK_ID_PREV").count() + 1e-5)).alias("PREV_REFUSAL_RATIO"),
    ])

    # Roll up joined POS features
    if pos_agg is not None:
        pos_cols = ["POS_SK_DPD_MAX", "POS_SK_DPD_DEF_MAX", "POS_LATE_PAYMENT_COUNT"]
        agg_exprs.extend(num_aggregations(pos_cols, aggs=["max", "mean"], prefix="PREV_"))

    # Roll up joined Credit Card features
    if cc_agg is not None:
        cc_cols = ["CC_UTILIZATION_MAX", "CC_UTILIZATION_MEAN", "CC_SHORTFALL_SUM", "CC_SK_DPD_MAX"]
        agg_exprs.extend(num_aggregations(cc_cols, aggs=["max", "mean", "sum"], prefix="PREV_"))

    # Roll up joined Installment features
    if inst_agg is not None:
        inst_cols = [
            "INST_SHORTFALL_SUM",
            "INST_SHORTFALL_MAX",
            "INST_DAYS_DELAY_MAX",
            "INST_DAYS_DELAY_MEAN",
            "INST_LATE_COUNT",
            "INST_LATE_RATIO",
            "INST_PAYMENT_RATE",
        ]
        agg_exprs.extend(num_aggregations(inst_cols, aggs=["max", "mean", "sum"], prefix="PREV_"))

    agg_prev = prev.group_by(PRIMARY_ID).agg(agg_exprs)
    print(f"Created {len(agg_prev.columns) - 1} previous application features for {len(agg_prev):,} applicants.")
    return agg_prev


def run_previous_pipeline() -> pl.DataFrame:
    """Executes the full previous application relational aggregation pipeline."""
    pos_agg = aggregate_pos_cash()
    cc_agg = aggregate_credit_card()
    inst_agg = aggregate_installments()
    prev_agg = aggregate_previous_applications(
        pos_agg=pos_agg, cc_agg=cc_agg, inst_agg=inst_agg
    )
    return prev_agg


if __name__ == "__main__":
    prev_features = run_previous_pipeline()
    output_path = Path("data/processed/previous_application_features.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prev_features.write_parquet(output_path)
    print(f"Successfully saved previous application features to {output_path}")
