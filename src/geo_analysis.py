"""Reusable geographical analysis and Folium mapping helpers for Task 4."""

from pathlib import Path
import folium
from folium.plugins import HeatMap, MarkerCluster
import pandas as pd


def load_and_validate_geo_data(csv_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw CSV, flag valid coordinates, and return (full_df, valid_geo_df)."""
    df = pd.read_csv(csv_path)
    valid_mask = (
        df["Latitude"].notna()
        & df["Longitude"].notna()
        & (df["Latitude"] != 0)
        & (df["Longitude"] != 0)
        & df["Latitude"].between(-90, 90)
        & df["Longitude"].between(-180, 180)
    )
    df["valid_coords"] = valid_mask
    geo_df = df[valid_mask].copy()
    return df, geo_df


def summarize_by_location(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate restaurant counts, rated-only average rating, and price range by location."""
    rated = df[df["Aggregate rating"] > 0]
    counts = df.groupby(group_col).agg(
        total_restaurants=("Restaurant ID", "count"),
        avg_price_range=("Price range", "mean"),
        pct_online_delivery=("Has Online delivery", lambda s: (s == "Yes").mean() * 100),
        pct_table_booking=("Has Table booking", lambda s: (s == "Yes").mean() * 100),
    )
    rated_stats = rated.groupby(group_col).agg(
        rated_count=("Aggregate rating", "count"),
        avg_rating_rated=("Aggregate rating", "mean"),
    )
    summary = counts.join(rated_stats, how="left")
    summary["rated_count"] = summary["rated_count"].fillna(0).astype(int)
    summary["avg_rating_rated"] = summary["avg_rating_rated"].round(3)
    summary["avg_price_range"] = summary["avg_price_range"].round(2)
    summary["pct_online_delivery"] = summary["pct_online_delivery"].round(1)
    summary["pct_table_booking"] = summary["pct_table_booking"].round(1)
    return summary.sort_values("total_restaurants", ascending=False).reset_index()


def top_cuisines_by_location(
    df: pd.DataFrame,
    group_col: str,
    locations: list[str],
    top_n: int = 5,
) -> pd.DataFrame:
    """Return top individual cuisines for each selected city or locality."""
    sub = df[df[group_col].isin(locations) & df["Cuisines"].notna()].copy()
    sub["cuisine_item"] = sub["Cuisines"].str.split(",")
    exploded = sub.explode("cuisine_item")
    exploded["cuisine_item"] = exploded["cuisine_item"].str.strip()
    exploded = exploded[exploded["cuisine_item"] != ""]

    counts = (
        exploded.groupby([group_col, "cuisine_item"])
        .size()
        .reset_index(name="mentions")
        .sort_values([group_col, "mentions"], ascending=[True, False])
    )
    return counts.groupby(group_col, sort=False).head(top_n).reset_index(drop=True)


def build_clustered_map(
    geo_df: pd.DataFrame,
    output_html: str | Path,
    sample_n: int = 1500,
    random_state: int = 42,
) -> int:
    """Create an interactive Folium MarkerCluster map (sampled for fast rendering)."""
    n = min(sample_n, len(geo_df))
    sample_df = geo_df.sample(n=n, random_state=random_state)
    m = folium.Map(
        location=[28.6139, 77.2090],
        zoom_start=4,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, DeLorme, NAVTEQ, USGS, Intermap, iPC, NRCAN, Esri Japan, METI, Esri China (Hong Kong), Esri (Thailand), TomTom, 2012",
    )
    cluster = MarkerCluster(name="Restaurants (Sampled)").add_to(m)

    for row in sample_df.itertuples(index=False):
        popup_html = (
            f"<b>{row._1}</b><br>"
            f"ID: {row._0}<br>"
            f"City: {row.City}<br>"
            f"Cuisines: {row.Cuisines}<br>"
            f"Price Range: {row._16} | Rating: {row._17}"
        )
        folium.Marker(
            location=[row.Latitude, row.Longitude],
            popup=folium.Popup(popup_html, max_width=260),
        ).add_to(cluster)

    m.save(str(output_html))
    return n


def build_density_heatmap(geo_df: pd.DataFrame, output_html: str | Path) -> int:
    """Create an interactive Folium HeatMap using all valid coordinates."""
    m = folium.Map(
        location=[28.6139, 77.2090],
        zoom_start=4,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, DeLorme, NAVTEQ, USGS, Intermap, iPC, NRCAN, Esri Japan, METI, Esri China (Hong Kong), Esri (Thailand), TomTom, 2012",
    )
    heat_data = geo_df[["Latitude", "Longitude"]].values.tolist()
    HeatMap(heat_data, radius=10, blur=12, min_opacity=0.35).add_to(m)
    m.save(str(output_html))
    return len(heat_data)
