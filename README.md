# Restaurant Intelligence — Data Science & Machine Learning Portfolio

An end-to-end data science internship project analyzing **`9,551` restaurants across `15` countries and `141` cities** (`data/raw/Dataset.csv`). The project covers exploratory data analysis, aggregate rating prediction, content-based restaurant recommendations, primary cuisine classification, and geospatial analytics.

---

## Internship Objectives

1. **Exploratory Data Analysis (EDA):** Audit data quality, missing values, multi-currency scales, `'Not rated'` (`0.0`) records, encoding anomalies, and feature relationships.
2. **Task 1 — Restaurant Aggregate Rating Prediction:** Build and tune regression pipelines to predict `Aggregate rating` without target leakage.
3. **Task 2 — Restaurant Recommendation System:** Build a content-based recommender combining multi-hot cuisine cosine similarity, strict/soft price matching, ratings, and popularity.
4. **Task 3 — Cuisine Classification:** Predict primary cuisine categories from non-leaking restaurant metadata and evaluate class-imbalance trade-offs.
5. **Task 4 — Geographical Analysis:** Analyze city/locality concentration, rated averages, pricing tiers, cuisine hotspots, and interactive Folium maps.

---

## Dataset Overview

- **Source:** `data/raw/Dataset.csv` (`9,551` rows × `21` columns, `2.25 MB`)
- **Key Features:** `Restaurant ID`, `Restaurant Name`, `Country Code`, `City`, `Locality`, `Latitude`, `Longitude`, `Cuisines`, `Average Cost for two`, `Currency`, `Has Table booking`, `Has Online delivery`, `Is delivering now`, `Price range` (`1–4`), `Aggregate rating` (`0.0` or `1.8–4.9`), `Rating color`, `Rating text`, `Votes`.
- **Geographic Skew:** `Country Code 1` (India) represents **`90.59%`** (`8,652` rows), and the 5 Delhi-NCR cities (`New Delhi`, `Gurgaon`, `Noida`, `Faridabad`, `Ghaziabad`) account for **`83.21%`** (`7,947` rows).

---

## Technologies & Libraries

- **Language:** Python `3.11.9`
- **Data & Numerics:** `pandas` `3.1.2`, `numpy` `2.4.6`
- **Machine Learning:** `scikit-learn` `1.9.1`, `joblib` `1.6.0`
- **Visualization & Mapping:** `matplotlib` `3.11.2`, `seaborn` `0.13.2`, `plotly` `7.2.0`, `folium` `1.0.0`
- **Notebooks:** `jupyter` `1.1.1`, `ipykernel` `7.4.0`

---

## Project Folder Structure

```text
Internship_Portfolio/
├── data/
│   ├── raw/                          # Original Dataset.csv (untouched, gitignored)
│   └── processed/                    # Reserved for intermediate processed data
├── notebooks/
│   ├── 01_eda_and_data_cleaning.ipynb
│   ├── 02_rating_prediction.ipynb
│   ├── 03_recommendation_system.ipynb
│   ├── 04_cuisine_classification.ipynb
│   └── 05_geographical_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── rating_model.py
│   ├── recommender.py
│   ├── cuisine_classifier.py
│   └── geo_analysis.py
├── outputs/
│   ├── figures/                      # Saved PNG charts (32 figures)
│   ├── maps/                         # Interactive Folium HTML maps (2 maps)
│   ├── models/                       # Saved .joblib pipelines (gitignored)
│   ├── rating_test_predictions.csv
│   ├── sample_recommendations.csv
│   ├── cuisine_test_predictions.csv
│   ├── geo_city_summary.csv
│   └── geo_locality_summary.csv
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Workflow & Task Summaries

### EDA: Data Quality & Feature Insights
- **Notebook:** [`notebooks/01_eda_and_data_cleaning.ipynb`](notebooks/01_eda_and_data_cleaning.ipynb)
- **Key Findings:**
  - `2,148` rows (`22.49%`) have `Aggregate rating == 0.0` (`'Not rated'`, `< 4` votes); excluding them shifts mean rating from `2.67` to `3.44`.
  - `9` rows (`0.09%`) are missing `Cuisines`; `0` exact duplicate rows or duplicate `Restaurant ID`s.
  - `499` rows (`5.22%`) have `0.0` in `Latitude` and/or `Longitude` (`497` at `(0, 0)`).
  - `12` currencies span `0` to `800,000` (`Average Cost for two`), so `Price range` (`1–4`) is used for cross-country modeling.
  - `Switch to order menu` is constant (`100%` `'No'`); `Rating color` and `Rating text` are exact rating-band encodings (excluded from rating prediction to prevent target leakage).

---

### Task 1: Restaurant Aggregate Rating Prediction
- **Notebook & Module:** [`notebooks/02_rating_prediction.ipynb`](notebooks/02_rating_prediction.ipynb) | [`src/rating_model.py`](src/rating_model.py)
- **Approach:** Filtered to `7,403` rated restaurants (`5,922` train / `1,481` test, `random_state=42`), imputed `0.0` coordinates on training data only, log-transformed `Votes` (`log1p`), and tuned `RandomForestRegressor` with `RandomizedSearchCV` (`cv=5`, `n_iter=20`, training data only).
- **Actual Test Metrics:**

| Model | Train R² | Test MAE | Test RMSE | Test R² | R² Gap (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned Random Forest (With Votes)** | `0.8191` | **`0.2395`** | **`0.3250`** | **`0.6585`** | **`0.1606`** |
| Random Forest (With Votes, Original) | `0.9430` | `0.2424` | `0.3285` | `0.6510` | `0.2920` |
| Ridge Regression | `0.5952` | `0.2532` | `0.3401` | `0.6260` | `-0.0308` |
| Tuned Random Forest (Without Votes) | `0.7574` | `0.2888` | `0.3737` | `0.5484` | `0.2090` |
| DummyRegressor (Mean Baseline) | `0.0000` | `0.4552` | `0.5561` | `-0.0001` | `0.0001` |

- **Top Features (Permutation Importance):** `log1p_Votes` (`0.7027`), `Latitude` (`0.0839`), `primary_cuisine` (`0.0834`), `Longitude` (`0.0581`), `Country Code` (`0.0521`).
- **Key Chart:** [`outputs/figures/task1_actual_vs_predicted.png`](outputs/figures/task1_actual_vs_predicted.png) | [`outputs/figures/task1_permutation_importance.png`](outputs/figures/task1_permutation_importance.png)

---

### Task 2: Content-Based Restaurant Recommendation System
- **Notebook & Module:** [`notebooks/03_recommendation_system.ipynb`](notebooks/03_recommendation_system.ipynb) | [`src/recommender.py`](src/recommender.py)
- **Approach:** Multi-hot encoded `144` individual cuisines (`MultiLabelBinarizer`), computed `cosine_similarity`, and ranked rated restaurants (`N = 7,403`) using a weighted composite score (`0.45` cuisine + `0.20` price + `0.20` rating + `0.15` `log1p(Votes)`), with `strict_price=True` by default and `(Restaurant Name, City)` deduplication.
- **Evaluation Across 5 Scenarios (`strict_price=True`):** `100.0%` exact price match, `100.0%` cuisine match (where cuisine was specified), `100.0%` minimum rating compliance, and `0` duplicate recommendations.
- **Outputs:** [`outputs/sample_recommendations.csv`](outputs/sample_recommendations.csv) | [`outputs/figures/task2_scenario_scores.png`](outputs/figures/task2_scenario_scores.png)

---

### Task 3: Cuisine Classification
- **Notebook & Module:** [`notebooks/04_cuisine_classification.ipynb`](notebooks/04_cuisine_classification.ipynb) | [`src/cuisine_classifier.py`](src/cuisine_classifier.py)
- **Approach:** Predicted primary cuisine across `19` classes (`9,542` valid rows; `101` rare primary cuisines `< 100` rows grouped into `'Other'`) using a stratified 80:20 split (`7,633` train / `1,909` test) and non-leaking features (`Price range`, `Latitude`, `Longitude`, `Country Code`, `City`, booking/delivery flags).
- **Actual Test Metrics (`N = 1,909`):**

| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (`balanced_subsample`) | `0.2090` | **`0.1400`** | `0.2304` | `0.1378` | `0.1600` |
| **Random Forest Classifier (Baseline)** | `0.3531` | `0.1116` | **`0.2741`** | **`0.1576`** | `0.1096` |
| Logistic Regression (Balanced) | `0.1042` | `0.0833` | `0.0880` | `0.1411` | **`0.1767`** |
| Logistic Regression (Standard) | **`0.3704`** | `0.0665` | `0.2346` | `0.1282` | `0.0833` |
| DummyClassifier (Most Frequent) | `0.3138` | `0.0251` | `0.1499` | `0.0165` | `0.0526` |

- **Key Finding:** Metadata alone cannot reliably separate overlapping cuisines without menu/dish text (`Macro F1 ≤ 0.14`), and accuracy alone is misleading (`DummyClassifier` scores `31.38%` accuracy with `0.0251` Macro F1).
- **Key Charts:** [`outputs/figures/task3_model_comparison.png`](outputs/figures/task3_model_comparison.png) | [`outputs/figures/task3_confusion_matrix.png`](outputs/figures/task3_confusion_matrix.png)

---

### Task 4: Geographical Analysis
- **Notebook & Module:** [`notebooks/05_geographical_analysis.ipynb`](notebooks/05_geographical_analysis.ipynb) | [`src/geo_analysis.py`](src/geo_analysis.py)
- **Key Findings:**
  - Excluded `499` zero/invalid coordinate rows from maps while keeping all `9,551` records in city/locality summaries.
  - Across cities with `rated_count >= 20`, city restaurant count correlates negatively with mean rating (`r = -0.327`) because Delhi-NCR includes many casual/budget eateries while smaller-sample cities are more curated.
  - Premium Delhi-NCR dining hubs (`Cyber Hub`, `Hauz Khas Village`, `Khan Market`, `Connaught Place`) average `3.78–3.86`, while budget localities (`Uttam Nagar`, `Shahdara`) average `2.91–3.00`.
- **Interactive Maps & Summaries:**
  - [`outputs/maps/restaurant_clusters_map.html`](outputs/maps/restaurant_clusters_map.html) (`1,500` sampled markers)
  - [`outputs/maps/restaurant_density_heatmap.html`](outputs/maps/restaurant_density_heatmap.html) (`9,052` valid coordinates)
  - [`outputs/geo_city_summary.csv`](outputs/geo_city_summary.csv) | [`outputs/geo_locality_summary.csv`](outputs/geo_locality_summary.csv)

---

## Limitations & Future Improvements

- **Geographic Concentration:** `83.21%` of records are in Delhi-NCR, limiting generalization to other regions.
- **Missing Text & User Signals:** Adding menu items, dish descriptions, or review text (NLP) would substantially improve cuisine classification and rating prediction.
- **No User Interaction History:** Collecting user clicks/orders would enable hybrid collaborative filtering in Task 2.

---

## Installation & Execution

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Place the dataset:** Ensure `Dataset.csv` is located at `data/raw/Dataset.csv`.
4. **Run notebooks in order (`01` through `05`):**
   ```powershell
   jupyter notebook
   ```
