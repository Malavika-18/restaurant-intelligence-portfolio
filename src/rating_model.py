"""Reusable data preparation, preprocessing, and evaluation helpers for Task 1: Rating Prediction."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES_WITH_VOTES = [
    "Price range",
    "log1p_Votes",
    "Latitude",
    "Longitude",
    "cuisine_count",
]

NUMERIC_FEATURES_NO_VOTES = [
    "Price range",
    "Latitude",
    "Longitude",
    "cuisine_count",
]

CATEGORICAL_FEATURES = [
    "Country Code",
    "City",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "primary_cuisine",
]


def load_and_prepare_rating_data(csv_path: str | Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load raw restaurant CSV, filter to rated rows, and engineer safe features."""
    df = pd.read_csv(csv_path)

    # Exclude unrated restaurants (0.0 means < 4 votes / 'Not rated', not a true zero rating)
    rated_df = df[df["Aggregate rating"] > 0].copy()

    # Treat 0.0 coordinates as invalid/missing so they are imputed on training data only
    rated_df.loc[rated_df["Latitude"] == 0, "Latitude"] = np.nan
    rated_df.loc[rated_df["Longitude"] == 0, "Longitude"] = np.nan

    # Engineer safe features
    rated_df["log1p_Votes"] = np.log1p(rated_df["Votes"])
    cuisines_str = rated_df["Cuisines"].fillna("")
    rated_df["cuisine_count"] = cuisines_str.apply(
        lambda x: len([c for c in x.split(",") if c.strip()])
    )
    rated_df["primary_cuisine"] = (
        rated_df["Cuisines"]
        .fillna("Unknown")
        .apply(lambda x: x.split(",")[0].strip() if x.strip() else "Unknown")
    )
    rated_df["Country Code"] = rated_df["Country Code"].astype(str)

    feature_cols = NUMERIC_FEATURES_WITH_VOTES + CATEGORICAL_FEATURES
    X = rated_df[feature_cols].copy()
    y = rated_df["Aggregate rating"].copy()
    return X, y, rated_df


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    min_frequency: int = 10,
) -> ColumnTransformer:
    """Build a ColumnTransformer with imputation, scaling, and rare-aware OneHotEncoder."""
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
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def build_model_pipeline(preprocessor: ColumnTransformer, model) -> Pipeline:
    """Combine a ColumnTransformer preprocessor with a scikit-learn regressor."""
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def evaluate_regression(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 for regression predictions."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def compute_permutation_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute test-set permutation importance on original input features."""
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "Feature": X_test.columns,
                "Importance Mean": result.importances_mean,
                "Importance Std": result.importances_std,
            }
        )
        .sort_values("Importance Mean", ascending=False)
        .reset_index(drop=True)
    )
