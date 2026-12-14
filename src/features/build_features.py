"""End-to-end feature pipeline orchestrator.
Constructs and persists Feature Set 1 (Application Baseline) and
Feature Set 2 (Full Relational Features + Domain Ratios).
"""

from pathlib import Path
import polars as pl

from src.config import (
    APPLICATION_TRAIN_PATH,
    PRIMARY_ID,
    PROCESSED_DATA_DIR,
    TARGET_COL,
)
from src.features.domain_ratios import add_domain_ratios, add_history_flags
from src.features.relational_bureau import run_bureau_pipeline
from src.features.relational_previous import run_previous_pipeline
from src.utils.memory import reduce_mem_usage


def build_and_save_all_features() -> None:
    """Orchestrates relational aggregation and saves both baseline and relational matrices."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    bureau_path = PROCESSED_DATA_DIR / "bureau_features.parquet"
    prev_path = PROCESSED_DATA_DIR / "previous_application_features.parquet"
    train_baseline_path = PROCESSED_DATA_DIR / "train_baseline.parquet"
    train_relational_path = PROCESSED_DATA_DIR / "train_relational.parquet"

    # 1. Bureau Pipeline
    if not bureau_path.exists():
        print("\n" + "=" * 60)
        print("PHASE 1: EXECUTING TWO-STAGE BUREAU PIPELINE")
        print("=" * 60)
        bureau_df = run_bureau_pipeline()
        bureau_df.write_parquet(bureau_path)
        print(f"Saved: {bureau_path}")
    else:
        print(f"\nFound cached bureau features at {bureau_path}")
        bureau_df = pl.read_parquet(bureau_path)

    # 2. Previous Applications Pipeline
    if not prev_path.exists():
        print("\n" + "=" * 60)
        print("PHASE 1: EXECUTING TWO-STAGE PREVIOUS APPLICATION PIPELINE")
        print("=" * 60)
        prev_df = run_previous_pipeline()
        prev_df.write_parquet(prev_path)
        print(f"Saved: {prev_path}")
    else:
        print(f"\nFound cached previous application features at {prev_path}")
        prev_df = pl.read_parquet(prev_path)

    # 3. Load Application Train
    print("\n" + "=" * 60)
    print("PHASE 1: ASSEMBLING FEATURE SETS 1 & 2")
    print("=" * 60)
    print(f"Loading {APPLICATION_TRAIN_PATH.name}...")
    app_train = pl.read_csv(APPLICATION_TRAIN_PATH)
    print(f"Base application shape: {app_train.shape}")

    # Save Feature Set 1 (Baseline Application Only)
    if not train_baseline_path.exists():
        print("Saving Feature Set 1 (Application Baseline)...")
        app_baseline_pd = app_train.to_pandas()
        app_baseline_pd = reduce_mem_usage(app_baseline_pd, verbose=True)
        app_baseline_pd.to_parquet(train_baseline_path, index=False)
        print(f"Saved Baseline Feature Set to: {train_baseline_path}")
    else:
        print(f"Baseline Feature Set already exists at: {train_baseline_path}")

    # Merge Relational Features for Feature Set 2
    if not train_relational_path.exists():
        print("\nMerging bureau and previous application features into application table...")
        app_relational = app_train.join(bureau_df, on=PRIMARY_ID, how="left")
        app_relational = app_relational.join(prev_df, on=PRIMARY_ID, how="left")

        # Add Domain Ratios
        app_relational = add_domain_ratios(add_history_flags(app_relational))

        print(f"Merged Relational Feature Matrix shape: {app_relational.shape}")

        # Convert to pandas and apply memory downcasting
        print("Applying memory downcasting...")
        app_relational_pd = app_relational.to_pandas()
        app_relational_pd = reduce_mem_usage(app_relational_pd, verbose=True)

        app_relational_pd.to_parquet(train_relational_path, index=False)
        print(f"\nSuccessfully built and saved Feature Set 2 to: {train_relational_path}")
    else:
        print(f"Relational Feature Set already exists at: {train_relational_path}")

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    build_and_save_all_features()
