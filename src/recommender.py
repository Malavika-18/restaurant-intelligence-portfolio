"""Content-based restaurant recommendation engine for Task 2."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer


OUTPUT_COLUMNS = [
    "Restaurant ID",
    "Restaurant Name",
    "City",
    "Locality",
    "Cuisines",
    "Price range",
    "price_match",
    "Aggregate rating",
    "Votes",
    "match_score",
]


def load_and_prepare_recommender_data(csv_path: str | Path) -> pd.DataFrame:
    """Load raw CSV without modifying it and prepare clean rated records."""
    df = pd.read_csv(csv_path)

    # Exclude unrated restaurants (0.0 means 'Not rated', not a genuine zero)
    rec_df = df[df["Aggregate rating"] > 0].copy()

    # Handle missing cuisines without inventing a real cuisine
    rec_df["Cuisines"] = rec_df["Cuisines"].fillna("Unknown")
    rec_df["cuisine_list"] = rec_df["Cuisines"].apply(
        lambda s: [c.strip() for c in str(s).split(",") if c.strip()]
    )
    rec_df["log1p_Votes"] = np.log1p(rec_df["Votes"])
    return rec_df.reset_index(drop=True)


def build_cuisine_matrix(rec_df: pd.DataFrame) -> tuple[np.ndarray, MultiLabelBinarizer]:
    """Multi-hot encode comma-separated cuisines for cosine similarity."""
    mlb = MultiLabelBinarizer()
    cuisine_matrix = mlb.fit_transform(rec_df["cuisine_list"])
    return cuisine_matrix, mlb


def recommend_restaurants(
    rec_df: pd.DataFrame,
    cuisine_matrix: np.ndarray,
    mlb: MultiLabelBinarizer,
    city: str | None = None,
    cuisines: str | list[str] | None = None,
    price_range: int | None = None,
    min_rating: float = 0.0,
    top_n: int = 10,
    strict_price: bool = True,
) -> pd.DataFrame:
    """Recommend top N restaurants using content-based cosine similarity + weighted scoring."""
    mask = rec_df["Aggregate rating"] >= min_rating

    if city is not None and str(city).strip().lower() not in ("", "all"):
        mask &= rec_df["City"].str.strip().str.lower() == str(city).strip().lower()

    if price_range is not None and strict_price:
        mask &= rec_df["Price range"] == price_range

    candidates = rec_df[mask].copy()
    if candidates.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # 1. Cuisine similarity (cosine similarity on multi-hot vectors)
    if cuisines is not None:
        req_cuisines = [cuisines] if isinstance(cuisines, str) else list(cuisines)
        req_cuisines = [c.strip() for c in req_cuisines if c.strip() in mlb.classes_]
        if not req_cuisines:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        user_vec = mlb.transform([req_cuisines])
        cand_matrix = cuisine_matrix[candidates.index]
        cuisine_sim = cosine_similarity(user_vec, cand_matrix).ravel()
        candidates["cuisine_sim"] = cuisine_sim
        candidates = candidates[candidates["cuisine_sim"] > 0].copy()
        if candidates.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        candidates["cuisine_sim"] = 1.0

    # 2. Price range similarity & explicit match indicator
    if price_range is not None:
        candidates["price_sim"] = 1.0 - (candidates["Price range"] - price_range).abs() / 3.0
        candidates["price_match"] = candidates["Price range"] == price_range
    else:
        candidates["price_sim"] = 1.0
        candidates["price_match"] = True

    # 3. Normalized rating & popularity
    candidates["rating_norm"] = candidates["Aggregate rating"] / 5.0
    max_log_votes = rec_df["log1p_Votes"].max()
    candidates["pop_norm"] = candidates["log1p_Votes"] / max_log_votes if max_log_votes > 0 else 0.0

    # 4. Weighted composite score
    candidates["match_score"] = (
        0.45 * candidates["cuisine_sim"]
        + 0.20 * candidates["price_sim"]
        + 0.20 * candidates["rating_norm"]
        + 0.15 * candidates["pop_norm"]
    ).round(4)

    # Sort by score, then rating, then votes; deduplicate same restaurant name in same city
    candidates = candidates.sort_values(
        by=["match_score", "Aggregate rating", "Votes"], ascending=[False, False, False]
    )
    candidates = candidates.drop_duplicates(subset=["Restaurant Name", "City"], keep="first")

    return candidates[OUTPUT_COLUMNS].head(top_n).reset_index(drop=True)


def evaluate_recommendations(
    recs: pd.DataFrame,
    target_cuisines: str | list[str] | None = None,
    target_price: int | None = None,
    min_rating: float = 0.0,
) -> dict[str, float | int | str]:
    """Evaluate recommendation quality: exact price match, cuisine match, rating, duplicates."""
    if recs.empty:
        return {
            "count": 0,
            "cuisine_match_pct": "N/A" if target_cuisines is None else 0.0,
            "exact_price_pct": "N/A" if target_price is None else 0.0,
            "min_rating_ok_pct": 0.0,
            "duplicate_name_city": 0,
            "unique_localities": 0,
        }

    if target_cuisines is not None:
        req = {
            c.strip().lower()
            for c in ([target_cuisines] if isinstance(target_cuisines, str) else target_cuisines)
        }
        cuisine_ok: float | str = round(
            float(
                recs["Cuisines"]
                .apply(lambda s: any(c.strip().lower() in req for c in str(s).split(",")))
                .mean()
                * 100
            ),
            1,
        )
    else:
        cuisine_ok = "N/A"

    exact_price: float | str = (
        round(float((recs["Price range"] == target_price).mean() * 100), 1)
        if target_price is not None
        else "N/A"
    )
    rating_ok = round(float((recs["Aggregate rating"] >= min_rating).mean() * 100), 1)
    dups = int(recs.duplicated(subset=["Restaurant Name", "City"]).sum())

    return {
        "count": len(recs),
        "cuisine_match_pct": cuisine_ok,
        "exact_price_pct": exact_price,
        "min_rating_ok_pct": rating_ok,
        "duplicate_name_city": dups,
        "unique_localities": int(recs["Locality"].nunique()),
    }
