"""Reusable data preparation, pipeline, and evaluation helpers for Task 3: Cuisine Classification."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["Price range", "Latitude", "Longitude"]
CATEGORICAL_FEATURES = [
    "Country Code",
    "City",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
]


def load_and_prepare_cuisine_data(
    csv_path: str | Path,
    min_class_count: int = 100,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load raw CSV, extract primary cuisine, group rare classes into 'Other', and return safe features."""
    df = pd.read_csv(csv_path)

    # Exclude rows with missing Cuisines (do not invent labels)
    valid_df = df[df["Cuisines"].notna()].copy()

    # Extract primary (first-listed) cuisine
    valid_df["primary_cuisine"] = valid_df["Cuisines"].apply(
        lambda s: str(s).split(",")[0].strip()
    )
    raw_counts = valid_df["primary_cuisine"].value_counts()

    # Group rare primary cuisines (< min_class_count) into 'Other' for reliable stratified splitting
    keep_classes = set(raw_counts[raw_counts >= min_class_count].index)
    valid_df["cuisine_target"] = valid_df["primary_cuisine"].where(
        valid_df["primary_cuisine"].isin(keep_classes), other="Other"
    )

    # Treat 0.0 coordinates as missing so they are imputed on training data only
    valid_df.loc[valid_df["Latitude"] == 0, "Latitude"] = np.nan
    valid_df.loc[valid_df["Longitude"] == 0, "Longitude"] = np.nan
    valid_df["Country Code"] = valid_df["Country Code"].astype(str)

    X = valid_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = valid_df["cuisine_target"].copy()
    return X, y, valid_df, raw_counts


def build_cuisine_preprocessor(min_frequency: int = 10) -> ColumnTransformer:
    """Build ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def build_classifier_pipeline(preprocessor: ColumnTransformer, estimator) -> Pipeline:
    """Combine preprocessor and classifier into a single Pipeline."""
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def evaluate_classification(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Accuracy, Macro/Weighted F1, Macro Precision, and Macro Recall."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Weighted F1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Macro Precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Macro Recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def get_per_class_report(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """Return per-class precision, recall, F1, and support as a DataFrame."""
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rows = []
    for label, metrics in report_dict.items():
        if label in ("accuracy", "macro avg", "weighted avg"):
            continue
        rows.append(
            {
                "Cuisine Class": label,
                "Precision": round(metrics["precision"], 3),
                "Recall": round(metrics["recall"], 3),
                "F1-Score": round(metrics["f1-score"], 3),
                "Support": int(metrics["support"]),
            }
        )
    return pd.DataFrame(rows).sort_values("Support", ascending=False).reset_index(drop=True)


def predict_cuisine(pipeline: Pipeline, records: pd.DataFrame) -> np.ndarray:
    """Predict primary cuisine class for new restaurant feature rows."""
    return pipeline.predict(records[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
