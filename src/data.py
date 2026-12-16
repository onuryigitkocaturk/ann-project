"""Shared data preparation: study population, feature sets, splits, preprocessing.

Every model (Random Forest, MLP-A, MLP-B) imports from here, so all of them see
exactly the same rows, features and splits.

Key decisions (see the report's Methods section):

1. Study population. Records with an unknown aircraft (AC_CLASS missing, mostly
   carcasses found on the runway) almost never have DAMAGE_LEVEL assessed, and
   INDICATED_DAMAGE is then 0 by default. Their "0" means "not assessed", not
   "no damage". We keep only records where the aircraft is known and damage was
   assessed: 233,219 rows, 9.5% damaged, 98.7% of all damaged strikes retained.
   The project is about BIRD strikes, so non-bird wildlife is removed as well:
   SPECIES_ID starting with a digit (1 = mammals incl. bats, 2 = reptiles,
   3 = insects, 9 = mis-encoded mammal codes) and "Unknown bird or bat" (UNKBB).

2. Leakage. Only information available at the moment of the strike is used.
   Everything recorded afterwards (DAMAGE_LEVEL, DAM_*/STR_*/ING_*, EFFECT,
   COST_*, AOS, REMAINS_*, injuries, free-text REMARKS/COMMENTS, SOURCE, ...)
   is excluded simply by never being listed as a feature.

3. Two feature sets (answers the instructor's question on what is known when):
   - "A": operational - flight and aircraft conditions only.
   - "B": A + wildlife information (size, number struck, species), which is
     often identified or estimated only after the event.

4. Preprocessing is a sklearn ColumnTransformer that must be fitted on the
   training split only (imputation medians, one-hot categories, scaling,
   top-N species list).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
PARQUET = ROOT / "data" / "strikes.parquet"

TARGET = "INDICATED_DAMAGE"
SEED = 42

# --- feature definitions ---------------------------------------------------
# Numeric columns that get log1p before scaling (heavily right-skewed).
SKEWED_NUM = ["HEIGHT"]
PLAIN_NUM = ["SPEED", "AC_MASS", "NUM_ENGS"]
CYCLIC = ["MONTH_SIN", "MONTH_COS"]  # derived from INCIDENT_MONTH

CAT_A = ["PHASE_OF_FLIGHT", "TIME_OF_DAY", "SKY", "AC_CLASS", "TYPE_ENG"]
CAT_B_EXTRA = ["SIZE", "NUM_STRUCK"]
SPECIES = "SPECIES"
TOP_SPECIES = 30  # species kept as own category; the rest -> "infrequent"

# Chronological split boundaries (inclusive upper years).
CHRONO_TRAIN_END = 2018
CHRONO_VAL_END = 2021


def is_bird(species_id: pd.Series) -> pd.Series:
    """True for bird species codes (letter-initial), False for other wildlife."""
    sid = species_id.fillna("")
    return sid.str.match(r"^[A-Za-z]") & (sid != "UNKBB")


def load_dataset(population: str = "assessed", birds_only: bool = True) -> pd.DataFrame:
    """Load the parquet, apply the study population and derive helper columns.

    population="assessed": aircraft known AND damage level assessed (default).
    population="aircraft_known": also keeps reports with a blank damage level.
    population="all":      every record, as in the original proposal.
    birds_only=True:       drop mammals, reptiles, insects and bird-or-bat.
    """
    df = pd.read_parquet(PARQUET)
    if birds_only:
        df = df[is_bird(df["SPECIES_ID"])]
    if population == "assessed":
        df = df[df["AC_CLASS"].notna() & df["DAMAGE_LEVEL"].notna()]
    elif population == "aircraft_known":
        df = df[df["AC_CLASS"].notna()]
    elif population != "all":
        raise ValueError(f"unknown population {population!r}")

    df = df.copy()
    # Rare engine/aircraft codes (< 50 rows) merged so one-hot stays stable.
    for col in ["AC_CLASS", "TYPE_ENG"]:
        counts = df[col].value_counts()
        rare = counts[counts < 50].index
        df.loc[df[col].isin(rare), col] = "Other"
    df.loc[df["PHASE_OF_FLIGHT"] == "Unknown", "PHASE_OF_FLIGHT"] = pd.NA

    angle = 2 * np.pi * (df["INCIDENT_MONTH"] - 1) / 12
    df["MONTH_SIN"] = np.sin(angle)
    df["MONTH_COS"] = np.cos(angle)
    return df.reset_index(drop=True)


def feature_columns(feature_set: str) -> list:
    if feature_set == "A":
        return SKEWED_NUM + PLAIN_NUM + CYCLIC + CAT_A
    if feature_set == "B":
        return SKEWED_NUM + PLAIN_NUM + CYCLIC + CAT_A + CAT_B_EXTRA + [SPECIES]
    raise ValueError(f"unknown feature set {feature_set!r}")


def make_preprocessor(feature_set: str) -> ColumnTransformer:
    """Unfitted transformer. Fit it on the training split only."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    skewed = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    cats = CAT_A + (CAT_B_EXTRA if feature_set == "B" else [])
    parts = [
        ("skewed", skewed, SKEWED_NUM),
        ("num", numeric, PLAIN_NUM),
        ("cyclic", "passthrough", CYCLIC),
        ("cat", categorical, cats),
    ]
    if feature_set == "B":
        species = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(max_categories=TOP_SPECIES + 1,
                                     handle_unknown="infrequent_if_exist",
                                     sparse_output=False)),
        ])
        parts.append(("species", species, [SPECIES]))
    elif feature_set != "A":
        raise ValueError(f"unknown feature set {feature_set!r}")
    return ColumnTransformer(parts, verbose_feature_names_out=True)


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    """sklearn imputers dislike pandas NA in string columns; use np.nan."""
    X = X.copy()
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype).startswith("string"):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def split_random(df: pd.DataFrame, feature_set: str):
    """Stratified 70/15/15 split with a fixed seed. Returns dict of (X, y)."""
    X = _as_object(df[feature_columns(feature_set)])
    y = df[TARGET].to_numpy()
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    return {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}


def split_chrono(df: pd.DataFrame, feature_set: str):
    """Train <= 2018, validation 2019-2021, test 2022-2026."""
    X = _as_object(df[feature_columns(feature_set)])
    y = df[TARGET].to_numpy()
    year = df["INCIDENT_YEAR"].to_numpy()
    masks = {
        "train": year <= CHRONO_TRAIN_END,
        "val": (year > CHRONO_TRAIN_END) & (year <= CHRONO_VAL_END),
        "test": year > CHRONO_VAL_END,
    }
    return {k: (X[m], y[m]) for k, m in masks.items()}


def class_weights(y: np.ndarray) -> dict:
    """Balanced class weights from training labels: n / (2 * n_c)."""
    n, pos = len(y), int(y.sum())
    return {0: n / (2 * (n - pos)), 1: n / (2 * pos)}
