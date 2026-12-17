"""
Tier 0 — Data foundation for a retail credit PD model (SR 11-7 style validation project).

Produces a clean modeling dataset from the LendingClub accepted-loans file:
a well-defined binary target, exclusion of right-censored loans, a monthly
vintage label, and a chronological train / out-of-time (OOT) split.

Data: LendingClub public loan data 2007-2018Q4 (Kaggle "Lending Club Loan Data").
Expected location: data/accepted_2007_to_2018Q4.csv
"""

import pandas as pd
import numpy as np

DATA_PATH = "data/accepted_2007_to_2018Q4.csv"


# ---------------------------------------------------------------------------
# Step 1 — Load + initial health check
# ---------------------------------------------------------------------------
def load_raw(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Read the raw CSV. low_memory=False avoids chunk-wise dtype inference,
    which raises DtypeWarning on this file's mixed-type columns."""
    df = pd.read_csv(path, low_memory=False, nrows=nrows)
    return df


def initial_health_check(df: pd.DataFrame) -> None:
    """Print shape, text columns, missing rates and the loan_status
    distribution. Read-only; used to inform the target definition."""
    shape = df.shape
    object_cols = df.select_dtypes(include=["object", "str"]).columns
    missing_rate = df.isna().mean().sort_values(ascending=False)
    loan_status_count = df["loan_status"].value_counts()
    loan_status_rate = df["loan_status"].value_counts(normalize=True)
    print(shape)
    print(object_cols)
    print(missing_rate[missing_rate > 0])
    print(loan_status_count)
    print(loan_status_rate)


# ---------------------------------------------------------------------------
# Step 2 — Target definition
# ---------------------------------------------------------------------------
def define_target(df: pd.DataFrame) -> pd.DataFrame:
    """Map loan_status to a binary bad_flag and keep only loans whose
    lifecycle has resolved.

    Decisions:
      - Charged Off and Default (121+ days past due) are bad; Fully Paid is good.
      - Current / In Grace Period / Late are right-censored: their final
        outcome is unknown, so forcing either label would bias the target.
        They are excluded entirely.
      - "Does not meet the credit policy" loans were originated under a
        retired underwriting policy and are not representative of the
        population a current-policy PD model would score; excluded.
    """
    df["bad_flag"] = df["loan_status"].map({"Fully Paid": 0, "Charged Off": 1, "Default": 1})
    df = df.dropna(subset="bad_flag")
    df["bad_flag"] = df["bad_flag"].astype(int)
    return df


# ---------------------------------------------------------------------------
# Step 3 — Time structure: vintage + out-of-time split
# ---------------------------------------------------------------------------
def add_vintage(df: pd.DataFrame) -> pd.DataFrame:
    """Parse issue_d and derive a monthly origination vintage (Period[M])."""
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["vintage"] = df["issue_d"].dt.to_period("M")
    return df


def train_oot_split(df: pd.DataFrame, cutoff_vintage) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: train <= cutoff, OOT = the 12 months after it.

    A random split would leak future information and mix resolved with
    unresolved lifecycles, so it is not used. Vintages beyond the OOT window
    (2016+) are dropped entirely: with data ending 2018Q4 they have not had
    time to mature, so their resolved-only bad rates are distorted by
    early-outcome selection.
    """
    train_data = df[df["vintage"] <= cutoff_vintage]
    oot_data = df[df["vintage"] > cutoff_vintage]

    upper_cutoff_vintage = cutoff_vintage + 12
    oot_data = oot_data[oot_data["vintage"] <= upper_cutoff_vintage]
    print(len(train_data), len(oot_data))
    print(train_data["vintage"].min(), oot_data["vintage"].min())
    print(train_data["vintage"].max(), oot_data["vintage"].max())
    print(train_data["bad_flag"].mean())
    print(oot_data["bad_flag"].mean())
    return train_data, oot_data


# ---------------------------------------------------------------------------
# Step 4 — Predictor quality screening
# ---------------------------------------------------------------------------
KEY_PREDICTORS = [
    "dti", "annual_inc", "fico_range_low", "fico_range_high",
    "emp_length", "revol_util", "open_acc", "delinq_2yrs",
]


def check_predictor_quality(df: pd.DataFrame, cols: list) -> None:
    """Missing-rate and outlier screening (observation only; handled in Tier 1).

    Findings on this data:
      - dti contains -1 (data error) and 999 (sentinel value for missing).
      - annual_inc has a heavy right tail (mean well above median).
      - emp_length is ~5.8% missing and the missingness is informative
        (MNAR: borrowers without stable employment tend not to report it),
        so it must not be mean-imputed; WOE binning gives missing its own bin.
    """
    print("=== missing rate ===")
    print(df[cols].isna().mean().sort_values(ascending=False))

    print("\n=== numeric summary ===")
    print(df[cols].describe())

    for col in cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            print(f"\n=== value counts: {col} ===")
            print(df[col].value_counts(dropna=False))

    # Empirical check that emp_length missingness carries risk signal
    print(df.groupby(df["emp_length"].isna())["bad_flag"].mean())


# ---------------------------------------------------------------------------
# Pipeline checkpoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_raw(DATA_PATH)
    initial_health_check(df)

    df = define_target(df)
    df = add_vintage(df)

    train_df, oot_df = train_oot_split(df, cutoff_vintage=pd.Period("2014-12", freq="M"))
    check_predictor_quality(df, KEY_PREDICTORS)
