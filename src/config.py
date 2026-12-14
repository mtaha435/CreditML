"""Global project configuration and path definitions.
"""
from pathlib import Path

# Base Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = ROOT_DIR / "models_cache"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Key Data Files
APPLICATION_TRAIN_PATH = RAW_DATA_DIR / "application_train.csv"
APPLICATION_TEST_PATH = RAW_DATA_DIR / "application_test.csv"
BUREAU_PATH = RAW_DATA_DIR / "bureau.csv"
BUREAU_BALANCE_PATH = RAW_DATA_DIR / "bureau_balance.csv"
PREVIOUS_APPLICATION_PATH = RAW_DATA_DIR / "previous_application.csv"
POS_CASH_BALANCE_PATH = RAW_DATA_DIR / "POS_CASH_balance.csv"
CREDIT_CARD_BALANCE_PATH = RAW_DATA_DIR / "credit_card_balance.csv"
INSTALLMENTS_PAYMENTS_PATH = RAW_DATA_DIR / "installments_payments.csv"

# Saved Splits Path
FOLD_SPLITS_PATH = SPLITS_DIR / "fold_splits.pkl"

# Global Constants
RANDOM_SEED = 42
N_FOLDS = 5
PRIMARY_ID = "SK_ID_CURR"
TARGET_COL = "TARGET"

# Sensitive Demographic Columns for Algorithmic Fairness Audit
SENSITIVE_ATTRS = {
    "gender": "CODE_GENDER",
    "days_birth": "DAYS_BIRTH",  # Converted to AGE_YEARS
}
