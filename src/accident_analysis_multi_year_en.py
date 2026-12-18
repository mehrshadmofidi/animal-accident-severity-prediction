"""
COMPLETE EXPLORATORY ANALYSIS - ROAD ACCIDENTS, 1 TO 3 YEARS

What this script does:
1) Loads one, two, or three accident Excel files.
2) Standardizes columns and adds a YEAR column.
3) Cleans key variables and creates derived variables.
4) Exports summary tables to CSV and Excel.
5) Generates plots in English, including year-over-year comparisons when multiple years are loaded.

Install:
    pip install pandas numpy matplotlib seaborn openpyxl plotly scipy

Run:
    python accident_analysis_multi_year_en.py

How to use:
    Edit the FILES_BY_YEAR dictionary below.
    You can include 1, 2, or 3 different years.
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# CONFIGURATION
# =========================
# Put here your 1, 2, or 3 Excel files.
# The key is the year you want to analyze.
FILES_BY_YEAR = {
    2022: {
        "file": Path("TABLA_ACCIDENTES_22.xlsx"),
        "sheet": "ACCIDENTES_22",
    },
    2023: {
        "file": Path("TABLA_ACCIDENTES_23.xlsx"),
        "sheet": "ACCIDENTES_23",
    },
    2024: {
        "file": Path("TABLA_ACCIDENTES_24 (1).XLSX"),
        "sheet": "ACCIDENTES_24",
    },
}

# If one year is not available yet, simply comment or delete it:
# FILES_BY_YEAR = {
#     2024: {"file": Path("TABLA_ACCIDENTES_24 (1).XLSX"), "sheet": "ACCIDENTES_24"},
# }

OUTPUT_DIR = Path("accident_analysis_output")
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (12, 7)
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 11

# English labels for coded variables.
MAP_DAY = {
    1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
    5: "Friday", 6: "Saturday", 7: "Sunday"
}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

MAP_MONTH = {
    1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December"
}
MONTH_ORDER = list(range(1, 13))

MAP_AREA_GROUPED = {1: "Interurban", 2: "Urban"}

# =========================
# HELPER FUNCTIONS
# =========================
def savefig(name: str, tight=True):
    """Save the active figure as PNG."""
    path = PLOTS_DIR / f"{name}.png"
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"[plot] {path}")


def clean_plot_labels(values):
    """Convert axis labels to safe text for Matplotlib."""
    ser = pd.Series(list(values), dtype="object")
    ser = ser.where(~pd.isna(ser), "Missing")
    return ser.map(lambda x: str(x)).tolist()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(" ", "_", regex=False)
        .str.replace("/", "_", regex=False)
    )
    return df


def load_accident_files(files_by_year: dict) -> pd.DataFrame:
    frames = []

    for year, cfg in files_by_year.items():
        file_path = Path(cfg["file"])
        sheet_name = cfg.get("sheet", 0)

        if not file_path.exists():
            print(f"[warning] File not found for {year}: {file_path}. Skipping this year.")
            continue

        print(f"Loading {year}: {file_path} | sheet: {sheet_name}")
        tmp = pd.read_excel(file_path, sheet_name=sheet_name)
        tmp = normalize_columns(tmp)

        # Keep the configured year as source of truth, but preserve original ANYO if it exists.
        tmp["SOURCE_YEAR"] = int(year)
        if "ANYO" not in tmp.columns:
            tmp["ANYO"] = int(year)

        frames.append(tmp)

    if not frames:
        raise FileNotFoundError(
            "No valid Excel files were loaded. Check FILES_BY_YEAR paths and sheet names."
        )

    # outer concat allows slightly different columns across years
    df = pd.concat(frames, ignore_index=True, sort=False)
    return df


def numeric_summary(df):
    num = df.select_dtypes(include=[np.number])
    if num.empty:
        return pd.DataFrame()
    out = num.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    out["missing"] = num.isna().sum()
    out["missing_%"] = (num.isna().mean() * 100).round(2)
    return out


def categorical_summary(df, max_unique=100):
    rows = []
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if df[col].dtype == "object" or nunique <= max_unique:
            vc = df[col].value_counts(dropna=False).head(10)
            rows.append({
                "column": col,
                "type": str(df[col].dtype),
                "unique_values": nunique,
                "missing": int(df[col].isna().sum()),
                "missing_%": round(df[col].isna().mean() * 100, 2),
                "top_10": " | ".join([f"{k}: {v}" for k, v in vc.items()])
            })
    return pd.DataFrame(rows)


def safe_group(df, group_cols, metrics=None):
    """Group data in a pandas-version-safe way."""
    existing = [c for c in group_cols if c in df.columns]
    if not existing:
        return pd.DataFrame()

    if metrics is None:
        metrics = [
            "TOTAL_VICTIMAS_24H",
            "TOTAL_MU24H",
            "TOTAL_HG24H",
            "TOTAL_HL24H",
            "TOTAL_VEHICULOS",
        ]
    metrics = [m for m in metrics if m in df.columns]

    named_aggs = {"accidents": (existing[0], "size")}
    for m in metrics:
        named_aggs[f"{m}_sum"] = (m, "sum")
        named_aggs[f"{m}_mean"] = (m, "mean")
        named_aggs[f"{m}_max"] = (m, "max")

    out = df.groupby(existing, dropna=False).agg(**named_aggs).reset_index()
    return out.sort_values("accidents", ascending=False)


def top_bar(df, col, n=20, title=None, xlabel="Number of accidents", filename=None, by_year=False):
    """Horizontal bar plot for the most frequent categories."""
    if col not in df.columns:
        return

    if by_year and "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1:
        top_categories = (
            df[col]
            .replace({999: np.nan, 998: np.nan})
            .dropna()
            .value_counts()
            .head(n)
            .index
        )
        tmp = df[df[col].isin(top_categories)].copy()
        if tmp.empty:
            return
        tmp[col] = tmp[col].astype(str)
        plt.figure(figsize=(13, max(6, n * 0.4)))
        sns.countplot(data=tmp, y=col, hue="SOURCE_YEAR", order=[str(x) for x in top_categories])
        plt.title(title or f"Top {n} {col} by year")
        plt.xlabel(xlabel)
        plt.ylabel(col)
        savefig(filename or f"top_{n}_{col}_by_year")
        return

    s = df[col].replace({999: np.nan, 998: np.nan}).dropna().value_counts().head(n).sort_values()
    if s.empty:
        return

    plt.figure(figsize=(12, max(5, n * 0.35)))
    s.index = clean_plot_labels(s.index)
    s.plot(kind="barh")
    plt.title(title or f"Top {n} - {col}")
    plt.xlabel(xlabel)
    plt.ylabel(col)
    savefig(filename or f"top_{n}_{col}")


def add_derived_variables(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for c in ["ANYO", "SOURCE_YEAR", "MES", "DIA_SEMANA", "HORA"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if {"ANYO", "MES"}.issubset(df.columns):
        df["MONTH_DATE"] = pd.to_datetime(
            dict(year=df["ANYO"], month=df["MES"], day=1),
            errors="coerce"
        )
        df["MONTH_NAME"] = df["MES"].map(MAP_MONTH).fillna(df["MES"].astype(str))

    if "DIA_SEMANA" in df.columns:
        df["DAY_NAME"] = df["DIA_SEMANA"].map(MAP_DAY).fillna(df["DIA_SEMANA"].astype(str))

    if "HORA" in df.columns:
        df["TIME_BAND"] = pd.cut(
            df["HORA"],
            bins=[-1, 5, 11, 17, 23],
            labels=[
                "Night 00-05",
                "Morning 06-11",
                "Afternoon 12-17",
                "Evening 18-23",
            ],
        )

    if "ZONA_AGRUPADA" in df.columns:
        df["AREA_GROUPED_TEXT"] = (
            df["ZONA_AGRUPADA"]
            .map(MAP_AREA_GROUPED)
            .fillna(df["ZONA_AGRUPADA"].astype(str))
        )

    for c in ["TOTAL_MU24H", "TOTAL_HG24H", "TOTAL_HL24H", "TOTAL_VICTIMAS_24H", "TOTAL_VEHICULOS"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "TOTAL_MU24H" in df.columns:
        df["FATAL_ACCIDENT_24H"] = df["TOTAL_MU24H"].fillna(0) > 0

    if "TOTAL_VICTIMAS_24H" in df.columns:
        deaths = df["TOTAL_MU24H"].fillna(0) if "TOTAL_MU24H" in df.columns else 0
        serious = df["TOTAL_HG24H"].fillna(0) if "TOTAL_HG24H" in df.columns else 0
        df["SERIOUS_OR_FATAL_ACCIDENT_24H"] = (deaths + serious) > 0
        df["VICTIMS_PER_ACCIDENT"] = df["TOTAL_VICTIMAS_24H"]

    if {"TOTAL_VICTIMAS_24H", "TOTAL_VEHICULOS"}.issubset(df.columns):
        df["VICTIMS_PER_VEHICLE"] = (
            df["TOTAL_VICTIMAS_24H"] / df["TOTAL_VEHICULOS"].replace(0, np.nan)
        )

    return df


# =========================
# LOAD DATA
# =========================
print("Loading Excel files...")
df = load_accident_files(FILES_BY_YEAR)
df_raw = df.copy()

print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]:,}")
print("Years loaded:", sorted(df["SOURCE_YEAR"].dropna().unique().astype(int).tolist()))

df = add_derived_variables(df)

# =========================
# SUMMARIES AND EXPORT
# =========================
summary_general = pd.DataFrame({
    "metric": [
        "accidents",
        "columns",
        "years_loaded",
        "victims_24h",
        "fatalities_24h",
        "serious_injuries_24h",
        "minor_injuries_24h",
        "vehicles_involved",
    ],
    "value": [
        len(df),
        df.shape[1],
        df["SOURCE_YEAR"].nunique() if "SOURCE_YEAR" in df.columns else 1,
        df.get("TOTAL_VICTIMAS_24H", pd.Series(dtype=float)).sum(),
        df.get("TOTAL_MU24H", pd.Series(dtype=float)).sum(),
        df.get("TOTAL_HG24H", pd.Series(dtype=float)).sum(),
        df.get("TOTAL_HL24H", pd.Series(dtype=float)).sum(),
        df.get("TOTAL_VEHICULOS", pd.Series(dtype=float)).sum(),
    ],
})

missing = pd.DataFrame({
    "column": df.columns,
    "missing": df.isna().sum().values,
    "missing_%": (df.isna().mean().values * 100).round(2),
    "type": [str(t) for t in df.dtypes.values],
    "unique_values": [df[c].nunique(dropna=True) for c in df.columns],
}).sort_values("missing_%", ascending=False)

num_sum = numeric_summary(df)
cat_sum = categorical_summary(df)

summary_general.to_csv(TABLES_DIR / "00_general_summary.csv", index=False, encoding="utf-8-sig")
missing.to_csv(TABLES_DIR / "01_missing_and_types.csv", index=False, encoding="utf-8-sig")
num_sum.to_csv(TABLES_DIR / "02_numeric_summary.csv", encoding="utf-8-sig")
cat_sum.to_csv(TABLES_DIR / "03_categorical_summary.csv", index=False, encoding="utf-8-sig")

groupings = {
    "by_year": ["SOURCE_YEAR"],
    "by_year_month": ["SOURCE_YEAR", "MES", "MONTH_NAME"],
    "by_month": ["MES", "MONTH_NAME"],
    "by_weekday": ["DIA_SEMANA", "DAY_NAME"],
    "by_hour": ["HORA"],
    "by_province": ["COD_PROVINCIA"],
    "by_municipality": ["COD_PROVINCIA", "COD_MUNICIPIO"],
    "by_area": ["AREA_GROUPED_TEXT"],
    "by_road_type": ["TIPO_VIA"],
    "by_accident_type": ["TIPO_ACCIDENTE"],
    "by_weather": ["CONDICION_METEO"],
    "by_lighting": ["CONDICION_ILUMINACION"],
    "by_road_surface": ["CONDICION_FIRME"],
    "by_junction": ["NUDO"],
    "by_road": ["CARRETERA"],
}

for name, cols in groupings.items():
    g = safe_group(df, cols)
    if not g.empty:
        g.to_csv(TABLES_DIR / f"04_{name}.csv", index=False, encoding="utf-8-sig")

with pd.ExcelWriter(OUTPUT_DIR / "accident_analysis_summary.xlsx", engine="openpyxl") as writer:
    summary_general.to_excel(writer, sheet_name="Summary", index=False)
    missing.head(200).to_excel(writer, sheet_name="Missing", index=False)
    if not num_sum.empty:
        num_sum.to_excel(writer, sheet_name="Numeric")
    cat_sum.to_excel(writer, sheet_name="Categorical", index=False)

    for name, cols in groupings.items():
        g = safe_group(df, cols)
        if not g.empty:
            g.head(5000).to_excel(writer, sheet_name=name[:31], index=False)

# =========================
# BASIC QUALITY AND STRUCTURE PLOTS
# =========================
plt.figure(figsize=(10, 5))
summary_general.set_index("metric")["value"].plot(kind="bar")
plt.title("General file summary")
plt.ylabel("Value")
plt.xticks(rotation=45, ha="right")
savefig("00_general_summary")

plt.figure(figsize=(12, 7))
missing_top = missing.head(30).sort_values("missing_%")
plt.barh(missing_top["column"], missing_top["missing_%"])
plt.title("Top 30 columns with most missing values")
plt.xlabel("% missing")
savefig("01_missing_top30")

sample = df.sample(min(len(df), 3000), random_state=42)
plt.figure(figsize=(16, 8))
sns.heatmap(sample.isna(), cbar=False, yticklabels=False)
plt.title("Missing values map - row sample")
plt.xlabel("Columns")
savefig("02_missing_heatmap_sample")

# =========================
# YEAR COMPARISON PLOTS
# =========================
if "SOURCE_YEAR" in df.columns:
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="SOURCE_YEAR", order=sorted(df["SOURCE_YEAR"].dropna().unique()))
    plt.title("Accidents by year")
    plt.xlabel("Year")
    plt.ylabel("Number of accidents")
    savefig("05_accidents_by_year")

    if "TOTAL_VICTIMAS_24H" in df.columns:
        yearly = df.groupby("SOURCE_YEAR", dropna=False)[
            [c for c in ["TOTAL_VICTIMAS_24H", "TOTAL_MU24H", "TOTAL_HG24H", "TOTAL_HL24H"] if c in df.columns]
        ].sum()
        yearly.plot(kind="bar", figsize=(12, 7))
        plt.title("Victims and severity totals by year - 24h")
        plt.xlabel("Year")
        plt.ylabel("Total")
        plt.xticks(rotation=0)
        savefig("06_victims_and_severity_by_year")

# =========================
# TIME PLOTS
# =========================
if "MES" in df.columns:
    plt.figure(figsize=(12, 6))
    if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1:
        sns.countplot(data=df, x="MES", hue="SOURCE_YEAR", order=MONTH_ORDER)
        plt.title("Accidents by month and year")
    else:
        sns.countplot(data=df, x="MES", order=MONTH_ORDER)
        plt.title("Accidents by month")
    plt.xlabel("Month")
    plt.ylabel("Number of accidents")
    savefig("10_accidents_by_month")

    if "TOTAL_VICTIMAS_24H" in df.columns:
        if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1:
            tmp = (
                df.groupby(["SOURCE_YEAR", "MES"], dropna=False)["TOTAL_VICTIMAS_24H"]
                .sum()
                .reset_index()
            )
            plt.figure(figsize=(13, 7))
            sns.lineplot(data=tmp, x="MES", y="TOTAL_VICTIMAS_24H", hue="SOURCE_YEAR", marker="o")
            plt.title("Victims by month and year - 24h")
            plt.xlabel("Month")
            plt.ylabel("Victims 24h")
            savefig("11_victims_by_month_and_year")
        else:
            tmp = df.groupby("MES", dropna=False)[
                [c for c in ["TOTAL_VICTIMAS_24H", "TOTAL_MU24H", "TOTAL_HG24H", "TOTAL_HL24H"] if c in df.columns]
            ].sum()
            tmp = tmp.reindex(MONTH_ORDER)
            tmp.plot(kind="line", marker="o", figsize=(13, 7))
            plt.title("Victims by month - 24h")
            plt.xlabel("Month")
            plt.ylabel("Total")
            savefig("11_victims_by_month_lines")

if "DAY_NAME" in df.columns:
    plt.figure(figsize=(12, 6))
    if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1:
        sns.countplot(data=df, x="DAY_NAME", hue="SOURCE_YEAR", order=DAY_ORDER)
        plt.title("Accidents by weekday and year")
    else:
        sns.countplot(data=df, x="DAY_NAME", order=DAY_ORDER)
        plt.title("Accidents by weekday")
    plt.xlabel("Weekday")
    plt.ylabel("Number of accidents")
    plt.xticks(rotation=30, ha="right")
    savefig("12_accidents_by_weekday")

if "HORA" in df.columns:
    hour_order = sorted(df["HORA"].dropna().unique())
    plt.figure(figsize=(13, 6))
    if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1:
        sns.countplot(data=df, x="HORA", hue="SOURCE_YEAR", order=hour_order)
        plt.title("Accidents by hour and year")
    else:
        sns.countplot(data=df, x="HORA", order=hour_order)
        plt.title("Accidents by hour")
    plt.xlabel("Hour")
    plt.ylabel("Number of accidents")
    savefig("13_accidents_by_hour")

if {"DAY_NAME", "HORA"}.issubset(df.columns):
    heat = pd.crosstab(df["DAY_NAME"], df["HORA"]).reindex(DAY_ORDER)
    plt.figure(figsize=(16, 6))
    sns.heatmap(heat, cmap="YlOrRd", annot=False)
    plt.title("Heatmap: accidents by weekday and hour")
    plt.xlabel("Hour")
    plt.ylabel("Weekday")
    savefig("14_heatmap_weekday_hour")

if {"MES", "DAY_NAME"}.issubset(df.columns):
    heat = pd.crosstab(df["DAY_NAME"], df["MES"]).reindex(DAY_ORDER)
    plt.figure(figsize=(14, 6))
    sns.heatmap(heat, cmap="Blues", annot=True, fmt=".0f")
    plt.title("Heatmap: accidents by weekday and month")
    plt.xlabel("Month")
    plt.ylabel("Weekday")
    savefig("15_heatmap_weekday_month")

# =========================
# SEVERITY PLOTS
# =========================
severity_cols = [
    c for c in ["TOTAL_MU24H", "TOTAL_HG24H", "TOTAL_HL24H", "TOTAL_VICTIMAS_24H", "TOTAL_VEHICULOS"]
    if c in df.columns
]
if severity_cols:
    totals = df[severity_cols].sum().sort_values()
    plt.figure(figsize=(10, 6))
    totals.plot(kind="barh")
    plt.title("Severity and vehicle totals")
    plt.xlabel("Total")
    savefig("20_severity_totals")

    for c in severity_cols:
        plt.figure(figsize=(10, 5))
        sns.histplot(df[c].dropna(), bins=30, kde=False)
        plt.title(f"Distribution of {c}")
        plt.xlabel(c)
        plt.ylabel("Frequency")
        savefig(f"21_hist_{c}")

if "FATAL_ACCIDENT_24H" in df.columns:
    plt.figure(figsize=(7, 5))
    df["FATAL_ACCIDENT_24H"].value_counts().rename({False: "Non-fatal", True: "Fatal"}).plot(kind="bar")
    plt.title("Fatal vs non-fatal accidents - 24h")
    plt.ylabel("Number of accidents")
    plt.xticks(rotation=0)
    savefig("22_fatal_vs_non_fatal")

if {"TOTAL_VICTIMAS_24H", "TOTAL_VEHICULOS"}.issubset(df.columns):
    plt.figure(figsize=(10, 6))
    sample_scatter = df.sample(min(len(df), 10000), random_state=42)
    hue_col = "SOURCE_YEAR" if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1 else None
    sns.scatterplot(
        data=sample_scatter,
        x="TOTAL_VEHICULOS",
        y="TOTAL_VICTIMAS_24H",
        hue=hue_col,
        alpha=.45,
    )
    plt.title("Victims vs vehicles involved")
    plt.xlabel("Vehicles involved")
    plt.ylabel("Victims 24h")
    savefig("23_scatter_victims_vehicles")

# =========================
# CATEGORICAL PLOTS
# =========================
for col in [
    "COD_PROVINCIA", "COD_MUNICIPIO", "AREA_GROUPED_TEXT", "ZONA", "TIPO_VIA", "TIPO_ACCIDENTE",
    "TITULARIDAD_VIA", "NUDO", "NUDO_INFO", "CONDICION_NIVEL_CIRCULA", "CONDICION_FIRME",
    "CONDICION_ILUMINACION", "CONDICION_METEO", "CONDICION_NIEBLA", "CONDICION_VIENTO",
    "VISIB_RESTRINGIDA_POR", "ACERA", "TRAZADO_PLANTA", "SENTIDO_1F"
]:
    top_bar(df, col, n=20, filename=f"30_top_{col}")
    top_bar(df, col, n=20, filename=f"30_top_{col}_by_year", by_year=True)

# Road Pareto
if "CARRETERA" in df.columns:
    vc = df["CARRETERA"].dropna().value_counts().head(30)
    if not vc.empty:
        pareto = vc.cumsum() / vc.sum() * 100
        fig, ax1 = plt.subplots(figsize=(14, 7))
        vc.plot(kind="bar", ax=ax1)
        ax1.set_ylabel("Number of accidents")
        ax1.set_title("Pareto: top roads by number of accidents")
        ax1.tick_params(axis="x", rotation=70)
        ax2 = ax1.twinx()
        pareto.plot(ax=ax2, marker="o")
        ax2.set_ylabel("Cumulative % within top 30")
        savefig("31_pareto_roads_top30")

# Average severity by key categories
for col in ["TIPO_ACCIDENTE", "TIPO_VIA", "CONDICION_METEO", "CONDICION_ILUMINACION", "AREA_GROUPED_TEXT", "NUDO"]:
    if col in df.columns and "TOTAL_VICTIMAS_24H" in df.columns:
        tmp = df.groupby(col, dropna=False).agg(
            accidents=(col, "size"),
            average_victims=("TOTAL_VICTIMAS_24H", "mean"),
            total_victims=("TOTAL_VICTIMAS_24H", "sum"),
            total_fatalities=("TOTAL_MU24H", "sum") if "TOTAL_MU24H" in df.columns else ("TOTAL_VICTIMAS_24H", "sum")
        ).sort_values("accidents", ascending=False).head(20)

        tmp = tmp.sort_values("average_victims")
        plt.figure(figsize=(12, max(5, len(tmp) * .35)))
        labels = clean_plot_labels(tmp.index)
        values = pd.to_numeric(tmp["average_victims"], errors="coerce").fillna(0)
        plt.barh(labels, values)
        plt.title(f"Average victims per accident - {col}")
        plt.xlabel("Average victims 24h")
        plt.ylabel(col)
        savefig(f"32_average_severity_{col}")

# =========================
# FATALITIES BY USER / VEHICLE TYPE
# =========================
mu_cols_24h = [c for c in df.columns if c.startswith("TOT_") and c.endswith("_MU24H")]
mu_cols_30d = [c for c in df.columns if c.startswith("TOT_") and c.endswith("_MU30DF")]

for cols, label in [(mu_cols_24h, "24h"), (mu_cols_30d, "30d")]:
    if cols:
        totals = df[cols].sum().sort_values()
        if label == "24h":
            totals.index = totals.index.str.replace("TOT_", "", regex=False).str.replace("_MU24H", "", regex=False)
        else:
            totals.index = totals.index.str.replace("TOT_", "", regex=False).str.replace("_MU30DF", "", regex=False)

        plt.figure(figsize=(12, 7))
        totals.index = clean_plot_labels(totals.index)
        totals = pd.to_numeric(totals, errors="coerce").fillna(0)
        totals.plot(kind="barh")
        plt.title(f"Fatalities by user/vehicle type - {label}")
        plt.xlabel("Total fatalities")
        savefig(f"40_fatalities_by_user_type_{label}")

# =========================
# NUMERIC CORRELATIONS
# =========================
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_for_corr = [c for c in num_cols if df[c].nunique(dropna=True) > 1]

if len(num_for_corr) >= 2:
    corr = df[num_for_corr].corr(numeric_only=True)
    corr.to_csv(TABLES_DIR / "05_numeric_correlations.csv", encoding="utf-8-sig")

    plt.figure(figsize=(18, 14))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=.2)
    plt.title("Numeric correlation matrix")
    savefig("50_numeric_correlation", tight=False)

    corr_pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().reset_index()
    corr_pairs.columns = ["var1", "var2", "correlation"]
    corr_pairs["absolute_correlation"] = corr_pairs["correlation"].abs()
    corr_pairs.sort_values("absolute_correlation", ascending=False).head(100).to_csv(
        TABLES_DIR / "06_top_correlations.csv",
        index=False,
        encoding="utf-8-sig",
    )

# =========================
# OPTIONAL INTERACTIVE PLOTS WITH PLOTLY
# =========================
try:
    import plotly.express as px

    if "MES" in df.columns:
        if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1:
            tmp = df.groupby(["SOURCE_YEAR", "MES"], as_index=False).size().rename(columns={"size": "accidents"})
            fig = px.line(
                tmp,
                x="MES",
                y="accidents",
                color="SOURCE_YEAR",
                markers=True,
                title="Accidents by month and year",
            )
        else:
            tmp = df.groupby("MES", as_index=False).size().rename(columns={"size": "accidents"})
            fig = px.line(tmp, x="MES", y="accidents", markers=True, title="Accidents by month")
        fig.write_html(PLOTS_DIR / "interactive_accidents_by_month.html")

    if {"HORA", "DAY_NAME"}.issubset(df.columns):
        tmp = (
            pd.crosstab(df["DAY_NAME"], df["HORA"])
            .reset_index()
            .melt(id_vars="DAY_NAME", var_name="HORA", value_name="accidents")
        )
        fig = px.density_heatmap(
            tmp,
            x="HORA",
            y="DAY_NAME",
            z="accidents",
            title="Interactive heatmap: weekday and hour",
        )
        fig.write_html(PLOTS_DIR / "interactive_heatmap_weekday_hour.html")

    if "CARRETERA" in df.columns:
        tmp = df["CARRETERA"].dropna().value_counts().head(50).reset_index()
        tmp.columns = ["road", "accidents"]
        fig = px.treemap(tmp, path=["road"], values="accidents", title="Treemap: top roads")
        fig.write_html(PLOTS_DIR / "interactive_treemap_roads.html")

    if {"TOTAL_VEHICULOS", "TOTAL_VICTIMAS_24H"}.issubset(df.columns):
        sample_plot = df.sample(min(len(df), 15000), random_state=42)
        fig = px.scatter(
            sample_plot,
            x="TOTAL_VEHICULOS",
            y="TOTAL_VICTIMAS_24H",
            color="SOURCE_YEAR" if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1 else None,
            hover_data=[
                c for c in ["ID_ACCIDENTE", "SOURCE_YEAR", "MES", "HORA", "CARRETERA", "TIPO_ACCIDENTE"]
                if c in df.columns
            ],
            title="Victims vs vehicles - interactive",
        )
        fig.write_html(PLOTS_DIR / "interactive_scatter_victims_vehicles.html")

    print("[ok] Interactive Plotly charts created.")
except Exception as e:
    print(f"[warning] Interactive Plotly charts were not created: {e}")

# =========================
# AUTOMATIC TEXT REPORT
# =========================
report = []
report.append("# Automatic report - Road accidents")
report.append("")
report.append(f"- Rows: {len(df):,}")
report.append(f"- Original columns: {df_raw.shape[1]:,}")
if "SOURCE_YEAR" in df.columns:
    report.append(f"- Years loaded: {', '.join(map(str, sorted(df['SOURCE_YEAR'].dropna().unique().astype(int))))}")

if "TOTAL_VICTIMAS_24H" in df.columns:
    report.append(f"- Victims 24h: {df['TOTAL_VICTIMAS_24H'].sum():,.0f}")
if "TOTAL_MU24H" in df.columns:
    report.append(f"- Fatalities 24h: {df['TOTAL_MU24H'].sum():,.0f}")
if "TOTAL_HG24H" in df.columns:
    report.append(f"- Serious injuries 24h: {df['TOTAL_HG24H'].sum():,.0f}")
if "TOTAL_HL24H" in df.columns:
    report.append(f"- Minor injuries 24h: {df['TOTAL_HL24H'].sum():,.0f}")
if "TOTAL_VEHICULOS" in df.columns:
    report.append(f"- Vehicles involved: {df['TOTAL_VEHICULOS'].sum():,.0f}")

if "SOURCE_YEAR" in df.columns and df["SOURCE_YEAR"].nunique() > 1:
    report.append("")
    report.append("## Yearly accident count")
    top = df["SOURCE_YEAR"].value_counts().sort_index()
    for k, v in top.items():
        report.append(f"- {int(k)}: {v:,}")

for col in ["MES", "DAY_NAME", "HORA", "COD_PROVINCIA", "CARRETERA", "TIPO_ACCIDENTE", "TIPO_VIA", "CONDICION_METEO"]:
    if col in df.columns:
        top = df[col].value_counts(dropna=False).head(5)
        report.append("")
        report.append(f"## Top 5 {col}")
        for k, v in top.items():
            report.append(f"- {k}: {v:,}")

(OUTPUT_DIR / "automatic_report.md").write_text("\n".join(report), encoding="utf-8")

print("\nANALYSIS FINISHED")
print(f"Output folder: {OUTPUT_DIR.resolve()}")
print(f"Plots: {PLOTS_DIR.resolve()}")
print(f"Tables: {TABLES_DIR.resolve()}")
