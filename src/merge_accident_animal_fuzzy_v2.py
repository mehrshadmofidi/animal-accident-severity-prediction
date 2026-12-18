"""
Robust fuzzy merge between animal-related accident records and the general traffic accident table.

Inputs expected in the same folder as this script:
- ACC_ANIMALES_2022.xlsx
- TABLA_ACCIDENTES_22.xlsx

Outputs:
- merged_accidents_animals_scored.xlsx
- unmatched_animal_records.xlsx
- match_quality_summary.xlsx

What this script does:
1. Loads both Excel files.
2. Standardizes column names.
3. Creates comparable matching fields:
   - year / month / date when available
   - decimal hour
   - normalized road name
   - numeric KM
   - municipality / province when available
4. Finds candidate traffic records for each animal accident record.
5. Computes a score using:
   - temporal similarity
   - road similarity
   - geographic similarity
   - hour proximity
   - KM proximity
6. Assigns confidence level: HIGH, MEDIUM, LOW.
7. Saves detailed results and summaries.

Important note:
The animal file has FECHA_ACCIDENTE and HORA_ACCIDENTE.
The traffic file provided has ANYO, MES and HORA, but not FECHA_ACCIDENTE.
Therefore, for the traffic file the temporal score is based on year/month, not exact day.
"""

import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------

ANIMALS_FILE = "fixed_ACC_ANIMALES_2024.xlsx"
TRAFFIC_FILE = "TABLA_ACCIDENTES_24.xlsx"

OUTPUT_MERGED = "2024_merged_accidents_animals_scored.xlsx"
OUTPUT_UNMATCHED = "2024_unmatched_animal_records.xlsx"
OUTPUT_SUMMARY = "2024_match_quality_summary.xlsx"

# Candidate search windows.
MAX_HOUR_DIFFERENCE_HOURS = 3
MAX_KM_DIFFERENCE = 2.0

# Confidence thresholds.
HIGH_CONFIDENCE_THRESHOLD = 85
MEDIUM_CONFIDENCE_THRESHOLD = 65

# Score weights.
WEIGHTS = {
    "temporal_similarity": 0.20,
    "hour_similarity": 0.20,
    "road_similarity": 0.25,
    "geographic_similarity": 0.20,
    "km_similarity": 0.15,
}

# Candidate search strategy.
# If no strict candidates are found, the script automatically broadens the search.
MIN_SCORE_TO_KEEP = 40

# ---------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------------

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return df


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    value = str(value).upper().strip()
    value = re.sub(r"\s+", " ", value)
    value = value.replace(".", "").replace(",", "")
    return value


def to_numeric(value):
    if pd.isna(value):
        return np.nan
    value = str(value).replace(",", ".").strip()
    return pd.to_numeric(value, errors="coerce")


def parse_date(value):
    if pd.isna(value):
        return pd.NaT
    return pd.to_datetime(value, errors="coerce", dayfirst=True)


def parse_hour(value):
    if pd.isna(value):
        return np.nan

    if isinstance(value, pd.Timestamp):
        return value.hour + value.minute / 60 + value.second / 3600

    if hasattr(value, "hour") and hasattr(value, "minute"):
        return value.hour + value.minute / 60 + value.second / 3600

    value_str = str(value).strip()

    try:
        numeric_value = float(value_str.replace(",", "."))
        if 0 <= numeric_value < 1:
            return numeric_value * 24
        if 0 <= numeric_value <= 24:
            return numeric_value
    except ValueError:
        pass

    parsed = pd.to_datetime(value_str, errors="coerce")
    if pd.isna(parsed):
        return np.nan

    return parsed.hour + parsed.minute / 60 + parsed.second / 3600


def text_similarity(a, b) -> float:
    a = normalize_text(a)
    b = normalize_text(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio() * 100


def circular_hour_difference(hour_a, hour_b):
    if pd.isna(hour_a) or pd.isna(hour_b):
        return np.nan
    diff = abs(hour_a - hour_b)
    return min(diff, 24 - diff)


def hour_similarity(hour_a, hour_b) -> float:
    diff = circular_hour_difference(hour_a, hour_b)
    if pd.isna(diff):
        return 0.0
    if diff > MAX_HOUR_DIFFERENCE_HOURS:
        return 0.0
    return max(0.0, 100 * (1 - diff / MAX_HOUR_DIFFERENCE_HOURS))


def km_similarity(km_a, km_b) -> float:
    if pd.isna(km_a) or pd.isna(km_b):
        return 0.0
    diff = abs(km_a - km_b)
    if diff > MAX_KM_DIFFERENCE:
        return 0.0
    return max(0.0, 100 * (1 - diff / MAX_KM_DIFFERENCE))


def temporal_similarity(animal_row, traffic_row) -> float:
    """Temporal score.

    If both full dates exist, compare exact date.
    If traffic only has year/month, compare year and month.
    """
    animal_date = animal_row.get("MATCH_DATE", pd.NaT)
    traffic_date = traffic_row.get("MATCH_DATE", pd.NaT)

    if not pd.isna(animal_date) and not pd.isna(traffic_date):
        diff_days = abs((animal_date.normalize() - traffic_date.normalize()).days)
        if diff_days == 0:
            return 100.0
        if diff_days == 1:
            return 50.0
        return 0.0

    animal_year = animal_row.get("MATCH_YEAR", np.nan)
    traffic_year = traffic_row.get("MATCH_YEAR", np.nan)
    animal_month = animal_row.get("MATCH_MONTH", np.nan)
    traffic_month = traffic_row.get("MATCH_MONTH", np.nan)

    if not pd.isna(animal_year) and not pd.isna(traffic_year):
        if int(animal_year) != int(traffic_year):
            return 0.0

        if not pd.isna(animal_month) and not pd.isna(traffic_month):
            return 100.0 if int(animal_month) == int(traffic_month) else 40.0

        return 70.0

    return 0.0


def geographic_similarity(animal_row, traffic_row) -> float:
    scores = []

    for col in ["COD_MUNICIPIO", "COD_PROVINCIA", "PROVINCIA_1F", "CCAA_1F", "SENTIDO_1F"]:
        if col in animal_row.index and col in traffic_row.index:
            a = normalize_text(animal_row[col])
            b = normalize_text(traffic_row[col])
            if a and b:
                scores.append(100.0 if a == b else 0.0)

    # If no common geographic fields exist, do not punish too much.
    if not scores:
        return 0.0

    return float(np.mean(scores))


def confidence_level(score: float) -> str:
    if score >= HIGH_CONFIDENCE_THRESHOLD:
        return "HIGH"
    if score >= MEDIUM_CONFIDENCE_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def build_match_reason(score_temporal, score_hour, score_road, score_geo, score_km, hour_diff, km_diff):
    reasons = []
    if score_temporal >= 90:
        reasons.append("same year/month or exact date")
    if score_hour >= 80:
        reasons.append("very close hour")
    elif score_hour > 0:
        reasons.append("hour within tolerance")
    if score_road >= 95:
        reasons.append("same road")
    elif score_road >= 70:
        reasons.append("similar road name")
    if score_geo >= 90:
        reasons.append("same geographic code")
    if score_km >= 80:
        reasons.append("very close KM")
    elif score_km > 0:
        reasons.append("KM within tolerance")

    if not reasons:
        reasons.append("weak partial match")

    return "; ".join(reasons) + f" | hour_diff={hour_diff}; km_diff={km_diff}"


def prepare_matching_fields(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    df = df.copy()

    # Date.
    if "FECHA_ACCIDENTE" in df.columns:
        df["MATCH_DATE"] = df["FECHA_ACCIDENTE"].apply(parse_date)
    else:
        df["MATCH_DATE"] = pd.NaT

    # Year.
    if "ANYO" in df.columns:
        df["MATCH_YEAR"] = pd.to_numeric(df["ANYO"], errors="coerce")
    elif "MATCH_DATE" in df.columns:
        df["MATCH_YEAR"] = df["MATCH_DATE"].dt.year
    else:
        df["MATCH_YEAR"] = np.nan

    # Month.
    if "MES" in df.columns:
        df["MATCH_MONTH"] = pd.to_numeric(df["MES"], errors="coerce")
    elif "MES_1F" in df.columns:
        df["MATCH_MONTH"] = pd.to_numeric(df["MES_1F"], errors="coerce")
    elif "MATCH_DATE" in df.columns:
        df["MATCH_MONTH"] = df["MATCH_DATE"].dt.month
    else:
        df["MATCH_MONTH"] = np.nan

    # Hour. Animal file uses HORA_ACCIDENTE, traffic file uses HORA.
    if "HORA_ACCIDENTE" in df.columns:
        df["MATCH_HOUR"] = df["HORA_ACCIDENTE"].apply(parse_hour)
    elif "HORA" in df.columns:
        df["MATCH_HOUR"] = df["HORA"].apply(parse_hour)
    else:
        df["MATCH_HOUR"] = np.nan

    # Road.
    if "CARRETERA" in df.columns:
        df["MATCH_ROAD"] = df["CARRETERA"].apply(normalize_text)
    else:
        df["MATCH_ROAD"] = ""

    # KM. This line fixes the previous MATCH_KM error.
    if "KM" in df.columns:
        df["MATCH_KM"] = df["KM"].apply(to_numeric)
    else:
        df["MATCH_KM"] = np.nan

    # Municipality.
    if "COD_MUNICIPIO" in df.columns:
        df["MATCH_MUNICIPALITY"] = df["COD_MUNICIPIO"].apply(normalize_text)
    else:
        df["MATCH_MUNICIPALITY"] = ""

    print(f"\nPrepared matching fields for {dataset_name}:")
    for col in ["MATCH_DATE", "MATCH_YEAR", "MATCH_MONTH", "MATCH_HOUR", "MATCH_ROAD", "MATCH_KM", "MATCH_MUNICIPALITY"]:
        non_null = df[col].notna().sum() if col not in ["MATCH_ROAD", "MATCH_MUNICIPALITY"] else (df[col] != "").sum()
        print(f"- {col}: {non_null:,} usable values")

    return df


def score_pair(animal_row, traffic_row):
    score_temporal = temporal_similarity(animal_row, traffic_row)
    score_hour = hour_similarity(animal_row["MATCH_HOUR"], traffic_row["MATCH_HOUR"])
    score_road = text_similarity(animal_row["MATCH_ROAD"], traffic_row["MATCH_ROAD"])
    score_geo = geographic_similarity(animal_row, traffic_row)
    score_km = km_similarity(animal_row["MATCH_KM"], traffic_row["MATCH_KM"])

    total_weight = sum(WEIGHTS.values())
    total_score = (
        WEIGHTS["temporal_similarity"] * score_temporal
        + WEIGHTS["hour_similarity"] * score_hour
        + WEIGHTS["road_similarity"] * score_road
        + WEIGHTS["geographic_similarity"] * score_geo
        + WEIGHTS["km_similarity"] * score_km
    ) / total_weight

    hour_diff = circular_hour_difference(animal_row["MATCH_HOUR"], traffic_row["MATCH_HOUR"])
    km_diff = abs(animal_row["MATCH_KM"] - traffic_row["MATCH_KM"]) if not pd.isna(animal_row["MATCH_KM"]) and not pd.isna(traffic_row["MATCH_KM"]) else np.nan

    return {
        "TEMPORAL_SIMILARITY": round(score_temporal, 2),
        "HOUR_SIMILARITY": round(score_hour, 2),
        "ROAD_SIMILARITY": round(score_road, 2),
        "GEOGRAPHIC_SIMILARITY": round(score_geo, 2),
        "KM_SIMILARITY": round(score_km, 2),
        "HOUR_DIFFERENCE": round(hour_diff, 3) if not pd.isna(hour_diff) else np.nan,
        "KM_DIFFERENCE": round(km_diff, 3) if not pd.isna(km_diff) else np.nan,
        "MATCHING_SCORE": round(total_score, 2),
        "CONFIDENCE_LEVEL": confidence_level(total_score),
        "MATCH_REASON": build_match_reason(score_temporal, score_hour, score_road, score_geo, score_km, hour_diff, km_diff),
    }


def filter_candidates(animal_row, traffic_df):
    """Return candidate traffic rows using progressively broader filters."""

    candidates = traffic_df

    # 1. Year and month are the strongest available temporal block.
    if not pd.isna(animal_row["MATCH_YEAR"]):
        candidates = candidates[candidates["MATCH_YEAR"] == animal_row["MATCH_YEAR"]]
    if len(candidates) > 0 and not pd.isna(animal_row["MATCH_MONTH"]):
        month_candidates = candidates[candidates["MATCH_MONTH"] == animal_row["MATCH_MONTH"]]
        if len(month_candidates) > 0:
            candidates = month_candidates

    # 2. Municipality block.
    if len(candidates) > 0 and animal_row["MATCH_MUNICIPALITY"]:
        muni_candidates = candidates[candidates["MATCH_MUNICIPALITY"] == animal_row["MATCH_MUNICIPALITY"]]
        if len(muni_candidates) > 0:
            candidates = muni_candidates

    # 3. Exact normalized road if available.
    if len(candidates) > 0 and animal_row["MATCH_ROAD"]:
        road_candidates = candidates[candidates["MATCH_ROAD"] == animal_row["MATCH_ROAD"]]
        if len(road_candidates) > 0:
            candidates = road_candidates

    # 4. Hour proximity.
    if len(candidates) > 0 and not pd.isna(animal_row["MATCH_HOUR"]):
        hour_candidates = candidates[
            candidates["MATCH_HOUR"].apply(
                lambda h: False if pd.isna(h) else circular_hour_difference(h, animal_row["MATCH_HOUR"]) <= MAX_HOUR_DIFFERENCE_HOURS
            )
        ]
        if len(hour_candidates) > 0:
            candidates = hour_candidates

    # 5. KM proximity.
    if len(candidates) > 0 and not pd.isna(animal_row["MATCH_KM"]):
        km_candidates = candidates[
            candidates["MATCH_KM"].apply(
                lambda km: False if pd.isna(km) else abs(km - animal_row["MATCH_KM"]) <= MAX_KM_DIFFERENCE
            )
        ]
        if len(km_candidates) > 0:
            candidates = km_candidates

    return candidates

# ---------------------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------------------

script_dir = Path(__file__).resolve().parent
animals_path = script_dir / ANIMALS_FILE
traffic_path = script_dir / TRAFFIC_FILE

animals = clean_column_names(pd.read_excel(animals_path))
traffic = clean_column_names(pd.read_excel(traffic_path))

print("Animal dataset shape:", animals.shape)
print("Traffic dataset shape:", traffic.shape)
print("\nAnimal columns:", list(animals.columns))
print("\nTraffic columns:", list(traffic.columns))

animals = prepare_matching_fields(animals, "animal dataset")
traffic = prepare_matching_fields(traffic, "traffic dataset")

animals = animals.reset_index(drop=True)
traffic = traffic.reset_index(drop=True)
animals["ANIMAL_ROW_ID"] = animals.index
traffic["TRAFFIC_ROW_ID"] = traffic.index

# ---------------------------------------------------------------------
# 4. EXACT MATCH ATTEMPT
# ---------------------------------------------------------------------

exact_matches = pd.DataFrame()

# The animal table has ID_NUM. The traffic table has ID_ACCIDENTE.
# They are not always the same coding system, but we test it anyway.
if "ID_NUM" in animals.columns and "ID_ACCIDENTE" in traffic.columns:
    exact_matches = animals.merge(
        traffic,
        left_on="ID_NUM",
        right_on="ID_ACCIDENTE",
        how="inner",
        suffixes=("_ANIMAL", "_TRAFFIC"),
    )
    print("\nExact matches using ID_NUM = ID_ACCIDENTE:", len(exact_matches))

# ---------------------------------------------------------------------
# 5. FUZZY MATCHING
# ---------------------------------------------------------------------

best_matches = []

for i, animal_row in animals.iterrows():
    if i % 1000 == 0:
        print(f"Processing animal row {i:,} / {len(animals):,}")

    candidates = filter_candidates(animal_row, traffic)

    best_match = None
    best_score = -1

    for _, traffic_row in candidates.iterrows():
        scored = score_pair(animal_row, traffic_row)
        if scored["MATCHING_SCORE"] > best_score:
            best_score = scored["MATCHING_SCORE"]
            best_match = {
                "ANIMAL_ROW_ID": animal_row["ANIMAL_ROW_ID"],
                "TRAFFIC_ROW_ID": traffic_row["TRAFFIC_ROW_ID"],
                "ANIMAL_ID_NUM": animal_row.get("ID_NUM", np.nan),
                "TRAFFIC_ID_ACCIDENTE": traffic_row.get("ID_ACCIDENTE", np.nan),
                "ANIMAL_DATE": animal_row.get("FECHA_ACCIDENTE", np.nan),
                "ANIMAL_HOUR": animal_row.get("HORA_ACCIDENTE", np.nan),
                "TRAFFIC_YEAR": traffic_row.get("ANYO", np.nan),
                "TRAFFIC_MONTH": traffic_row.get("MES", np.nan),
                "TRAFFIC_HOUR": traffic_row.get("HORA", np.nan),
                "ANIMAL_ROAD": animal_row.get("CARRETERA", np.nan),
                "TRAFFIC_ROAD": traffic_row.get("CARRETERA", np.nan),
                "ANIMAL_KM": animal_row.get("KM", np.nan),
                "TRAFFIC_KM": traffic_row.get("KM", np.nan),
                "ANIMAL_MUNICIPALITY": animal_row.get("COD_MUNICIPIO", np.nan),
                "TRAFFIC_MUNICIPALITY": traffic_row.get("COD_MUNICIPIO", np.nan),
                **scored,
            }

    if best_match is not None and best_match["MATCHING_SCORE"] >= MIN_SCORE_TO_KEEP:
        best_matches.append(best_match)

matches = pd.DataFrame(best_matches)
print("\nFuzzy matches kept:", len(matches))

# ---------------------------------------------------------------------
# 6. BUILD OUTPUT TABLES
# ---------------------------------------------------------------------

if len(matches) > 0:
    merged = matches.merge(
        animals,
        on="ANIMAL_ROW_ID",
        how="left",
        suffixes=("", "_ANIMAL_SOURCE"),
    ).merge(
        traffic,
        on="TRAFFIC_ROW_ID",
        how="left",
        suffixes=("_ANIMAL_SOURCE", "_TRAFFIC_SOURCE"),
    )
else:
    merged = pd.DataFrame()

matched_animal_ids = set(matches["ANIMAL_ROW_ID"]) if len(matches) > 0 else set()
unmatched_animals = animals[~animals["ANIMAL_ROW_ID"].isin(matched_animal_ids)].copy()

# ---------------------------------------------------------------------
# 7. SUMMARY
# ---------------------------------------------------------------------

if len(matches) > 0:
    summary_stats = pd.DataFrame({
        "METRIC": [
            "animal_rows",
            "traffic_rows",
            "fuzzy_matches_kept",
            "unmatched_animal_rows",
            "average_matching_score",
            "median_matching_score",
            "high_confidence_matches",
            "medium_confidence_matches",
            "low_confidence_matches",
            "average_temporal_similarity",
            "average_hour_similarity",
            "average_road_similarity",
            "average_geographic_similarity",
            "average_km_similarity",
        ],
        "VALUE": [
            len(animals),
            len(traffic),
            len(matches),
            len(unmatched_animals),
            round(matches["MATCHING_SCORE"].mean(), 2),
            round(matches["MATCHING_SCORE"].median(), 2),
            int((matches["CONFIDENCE_LEVEL"] == "HIGH").sum()),
            int((matches["CONFIDENCE_LEVEL"] == "MEDIUM").sum()),
            int((matches["CONFIDENCE_LEVEL"] == "LOW").sum()),
            round(matches["TEMPORAL_SIMILARITY"].mean(), 2),
            round(matches["HOUR_SIMILARITY"].mean(), 2),
            round(matches["ROAD_SIMILARITY"].mean(), 2),
            round(matches["GEOGRAPHIC_SIMILARITY"].mean(), 2),
            round(matches["KM_SIMILARITY"].mean(), 2),
        ],
    })

    confidence_breakdown = (
        matches.groupby("CONFIDENCE_LEVEL")
        .size()
        .reset_index(name="NUMBER_OF_MATCHES")
        .sort_values("CONFIDENCE_LEVEL")
    )
else:
    summary_stats = pd.DataFrame({
        "METRIC": ["animal_rows", "traffic_rows", "fuzzy_matches_kept", "unmatched_animal_rows"],
        "VALUE": [len(animals), len(traffic), 0, len(animals)],
    })
    confidence_breakdown = pd.DataFrame(columns=["CONFIDENCE_LEVEL", "NUMBER_OF_MATCHES"])

# ---------------------------------------------------------------------
# 8. SAVE OUTPUTS
# ---------------------------------------------------------------------

with pd.ExcelWriter(script_dir / OUTPUT_MERGED, engine="openpyxl") as writer:
    merged.to_excel(writer, sheet_name="merged_scored_matches", index=False)
    matches.to_excel(writer, sheet_name="match_scores_only", index=False)

unmatched_animals.to_excel(script_dir / OUTPUT_UNMATCHED, index=False)

with pd.ExcelWriter(script_dir / OUTPUT_SUMMARY, engine="openpyxl") as writer:
    summary_stats.to_excel(writer, sheet_name="summary_stats", index=False)
    confidence_breakdown.to_excel(writer, sheet_name="confidence_breakdown", index=False)

print("\nFiles created:")
print("-", OUTPUT_MERGED)
print("-", OUTPUT_UNMATCHED)
print("-", OUTPUT_SUMMARY)

print("\nSummary:")
print(summary_stats)
print("\nConfidence breakdown:")
print(confidence_breakdown)
