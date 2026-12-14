"""Domain-specific financial behavior and leverage ratio engineering.
Constructs high-signal risk indicators combining application and relational rollups.
"""

import polars as pl


def add_domain_ratios(df: pl.DataFrame) -> pl.DataFrame:
    """Computes financial leverage, repayment fidelity, and credit velocity ratios.

    Ratios are grouped into five categories:
      1. Application-level leverage & affordability
      2. Employment and demographic stability
      3. Bureau relational stress
      4. Previous application & installment repayment fidelity
      5. Credit card utilization and delinquency velocity

    All divisions use a small epsilon (+1.0 or +1e-5) to avoid divide-by-zero.
    Each expression is guarded by a column-existence check so the function is safe
    to call regardless of which relational tables were merged.

    Args:
        df: Polars DataFrame containing application and merged relational features.

    Returns:
        Polars DataFrame enriched with domain ratios.
    """
    print("Computing domain-specific behavioral and leverage ratios...")

    cols = set(df.columns)
    exprs = []

    # -------------------------------------------------------------------------
    # 1. Application-level leverage & affordability ratios
    # -------------------------------------------------------------------------
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= cols:
        exprs.append(
            (pl.col("AMT_ANNUITY") / (pl.col("AMT_INCOME_TOTAL") + 1.0))
            .alias("RATIO_ANNUITY_TO_INCOME")
        )
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= cols:
        exprs.append(
            (pl.col("AMT_CREDIT") / (pl.col("AMT_INCOME_TOTAL") + 1.0))
            .alias("RATIO_CREDIT_TO_INCOME")
        )
    if {"AMT_CREDIT", "AMT_ANNUITY"} <= cols:
        exprs.append(
            (pl.col("AMT_CREDIT") / (pl.col("AMT_ANNUITY") + 1.0))
            .alias("RATIO_CREDIT_TO_ANNUITY")
        )
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"} <= cols:
        exprs.append(
            (pl.col("AMT_GOODS_PRICE") / (pl.col("AMT_CREDIT") + 1.0))
            .alias("RATIO_GOODS_TO_CREDIT")
        )

    # -------------------------------------------------------------------------
    # 2. Employment and demographic stability ratios
    # -------------------------------------------------------------------------
    if {"DAYS_EMPLOYED", "DAYS_BIRTH"} <= cols:
        exprs.append(
            (pl.col("DAYS_EMPLOYED") / (pl.col("DAYS_BIRTH") + 1.0))
            .alias("RATIO_EMPLOYED_TO_BIRTH")
        )
    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"} <= cols:
        exprs.append(
            (pl.col("AMT_INCOME_TOTAL") / (pl.col("CNT_FAM_MEMBERS") + 1.0))
            .alias("RATIO_INCOME_PER_FAMILY_MEMBER")
        )

    # -------------------------------------------------------------------------
    # 3. Bureau relational stress ratios
    # -------------------------------------------------------------------------
    if {"BUREAU_AMT_CREDIT_SUM_DEBT_SUM", "BUREAU_AMT_CREDIT_SUM_SUM"} <= cols:
        exprs.append(
            (pl.col("BUREAU_AMT_CREDIT_SUM_DEBT_SUM") / (pl.col("BUREAU_AMT_CREDIT_SUM_SUM") + 1.0))
            .alias("RATIO_BUREAU_TOTAL_DEBT_TO_CREDIT")
        )
    if {"BUREAU_AMT_CREDIT_SUM_DEBT_SUM", "AMT_INCOME_TOTAL"} <= cols:
        exprs.append(
            (pl.col("BUREAU_AMT_CREDIT_SUM_DEBT_SUM") / (pl.col("AMT_INCOME_TOTAL") + 1.0))
            .alias("RATIO_BUREAU_DEBT_TO_INCOME")
        )

    # DPD frequency: share of observed bureau months that were delinquent.
    # Mean DPD months per bureau loan / mean months observed per bureau loan.
    if {"BUREAU_BB_STATUS_DPD_ANY_SUM_MEAN", "BUREAU_BB_MONTHS_COUNT_MEAN"} <= cols:
        exprs.append(
            (
                pl.col("BUREAU_BB_STATUS_DPD_ANY_SUM_MEAN")
                / (pl.col("BUREAU_BB_MONTHS_COUNT_MEAN") + 1e-5)
            ).alias("RATIO_BUREAU_DPD_MONTHS_FREQ")
        )

    # Recent vs lifetime delinquency velocity for bureau:
    # Uses the mean DPD-ANY ratio across loans (BUREAU_BB_STATUS_DPD_ANY_RATIO_MEAN) vs
    # worst-ever severity (BUREAU_BB_DPD_SEVERITY_MAX_MAX). A higher mean relative to max
    # indicates persistent / accelerating delinquency rather than a single historical spike.
    if {"BUREAU_BB_STATUS_DPD_ANY_RATIO_MEAN", "BUREAU_BB_DPD_SEVERITY_MAX_MAX"} <= cols:
        exprs.append(
            (
                pl.col("BUREAU_BB_STATUS_DPD_ANY_RATIO_MEAN")
                / (pl.col("BUREAU_BB_DPD_SEVERITY_MAX_MAX") + 1e-5)
            ).alias("RATIO_BUREAU_DPD_FREQ_TO_SEVERITY")
        )

    # -------------------------------------------------------------------------
    # 4. Previous application & installment repayment fidelity
    # -------------------------------------------------------------------------
    # Installment shortfall normalised by income (fix: correct rolled-up column name)
    if {"PREV_INST_SHORTFALL_SUM_SUM", "AMT_INCOME_TOTAL"} <= cols:
        exprs.append(
            (pl.col("PREV_INST_SHORTFALL_SUM_SUM") / (pl.col("AMT_INCOME_TOTAL") + 1.0))
            .alias("RATIO_INSTALLMENT_SHORTFALL_TO_INCOME")
        )

    # Historical credit granted vs requested (approval generosity signal)
    if {"PREV_AMT_CREDIT_SUM", "PREV_AMT_APPLICATION_SUM"} <= cols:
        exprs.append(
            (pl.col("PREV_AMT_CREDIT_SUM") / (pl.col("PREV_AMT_APPLICATION_SUM") + 1.0))
            .alias("RATIO_HISTORICAL_CREDIT_GRANTED_RATIO")
        )

    # Average payment rate across all previous contracts (1.0 = perfect payer)
    if "PREV_INST_PAYMENT_RATE_MEAN" in cols:
        exprs.append(
            pl.col("PREV_INST_PAYMENT_RATE_MEAN").alias("RATIO_PREV_PAYMENT_FIDELITY")
        )

    # Worst-ever late-payment ratio across previous contracts (delinquency recurrence)
    if "PREV_INST_LATE_RATIO_MAX" in cols:
        exprs.append(
            pl.col("PREV_INST_LATE_RATIO_MAX").alias("RATIO_PREV_LATE_PAYMENT_WORST")
        )

    # Recent vs lifetime delinquency velocity for installments:
    # mean late ratio (across all previous contracts) vs worst-ever max delay in days.
    if {"PREV_INST_LATE_RATIO_MEAN", "PREV_INST_DAYS_DELAY_MAX_MAX"} <= cols:
        exprs.append(
            (
                pl.col("PREV_INST_LATE_RATIO_MEAN")
                / (pl.col("PREV_INST_DAYS_DELAY_MAX_MAX") + 1e-5)
            ).alias("RATIO_PREV_DPD_FREQ_TO_SEVERITY")
        )

    # -------------------------------------------------------------------------
    # 5. Credit card utilization and delinquency velocity
    # -------------------------------------------------------------------------
    # Utilization relative to income (high utilization + high income = less risky)
    if {"PREV_CC_UTILIZATION_MAX_MAX", "AMT_INCOME_TOTAL"} <= cols:
        exprs.append(
            (pl.col("PREV_CC_UTILIZATION_MAX_MAX") / (pl.col("AMT_INCOME_TOTAL") + 1.0))
            .alias("RATIO_CC_MAX_UTILIZATION_TO_INCOME")
        )

    # Average utilization vs maximum: gap indicates erratic spending behavior
    if {"PREV_CC_UTILIZATION_MAX_MAX", "PREV_CC_UTILIZATION_MEAN_MEAN"} <= cols:
        exprs.append(
            (
                pl.col("PREV_CC_UTILIZATION_MAX_MAX")
                - pl.col("PREV_CC_UTILIZATION_MEAN_MEAN")
            ).alias("RATIO_CC_UTILIZATION_VOLATILITY")
        )

    # CC payment shortfall normalised by income
    if {"PREV_CC_SHORTFALL_SUM_SUM", "AMT_INCOME_TOTAL"} <= cols:
        exprs.append(
            (pl.col("PREV_CC_SHORTFALL_SUM_SUM") / (pl.col("AMT_INCOME_TOTAL") + 1.0))
            .alias("RATIO_CC_SHORTFALL_TO_INCOME")
        )

    df_out = df.with_columns(exprs)
    print(f"Added {len(exprs)} engineered domain ratios.")
    return df_out


def add_history_flags(df: pl.DataFrame) -> pl.DataFrame:
    """Add binary indicators for applicants with no bureau / previous-loan history.

    Left-joined relational features are null for these applicants; the flags let
    imputed models (and clustering) distinguish "no history" from "typical history".
    Must be called after the relational joins and before add_domain_ratios().
    """
    exprs = []
    if "BUREAU_LOAN_COUNT" in df.columns:
        exprs.append(pl.col("BUREAU_LOAN_COUNT").is_not_null().cast(pl.Int8).alias("BUREAU_HAS_HISTORY"))
    if "PREV_TOTAL_LOANS_COUNT" in df.columns:
        exprs.append(pl.col("PREV_TOTAL_LOANS_COUNT").is_not_null().cast(pl.Int8).alias("PREV_HAS_HISTORY"))
    return df.with_columns(exprs)
