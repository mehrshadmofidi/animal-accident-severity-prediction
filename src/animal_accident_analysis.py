"""
MULTI-YEAR ANIMAL ACCIDENT ANALYSIS
==================================

Features:
- Supports 1 to N years
- English plots/titles
- Comparative analysis between years
- Automatic conclusions report
- Additional plots for animal-related accidents
- Handles slightly corrupted XLSX metadata automatically

Required:
pip install pandas numpy matplotlib seaborn openpyxl plotly scipy

Usage:
python animal_accident_analysis.py
"""

from pathlib import Path
import zipfile
import tempfile
import shutil
import os
import re
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# CONFIG
# =========================================================

FILES_BY_YEAR = {
    2022: {"file": Path("ACC_ANIMALES_2022.xlsx")},
    2023: {"file": Path("ACC_ANIMALES_2023.xlsx")},
    2024: {"file": Path("ACC_ANIMALES_2024.xlsx")},
}

OUTPUT_DIR = Path("animal_accident_analysis_output")
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 7)

MONTHS = {
    1: "January", 2: "February", 3: "March",
    4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September",
    10: "October", 11: "November", 12: "December"
}

# =========================================================
# FIX BROKEN XLSX METADATA
# =========================================================

def repair_xlsx(path):
    fixed_path = path.parent / f"fixed_{path.name}"

    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(path, "r") as z:
            z.extractall(tmpdir)

        core = Path(tmpdir) / "docProps" / "core.xml"

        if core.exists():
            txt = core.read_text(encoding="utf-8")

            txt = re.sub(
                r'(\d{4}-\d{2}-)\s(\dT\d{2}:\d{2}:\d{2}Z)',
                r'\g<1>0\g<2>',
                txt
            )

            core.write_text(txt, encoding="utf-8")

        with zipfile.ZipFile(fixed_path, "w", zipfile.ZIP_DEFLATED) as z:
            for root, dirs, files in os.walk(tmpdir):
                for f in files:
                    full = Path(root) / f
                    arc = full.relative_to(tmpdir)
                    z.write(full, arc)

    return fixed_path

# =========================================================
# LOAD DATA
# =========================================================

dfs = []

for year, cfg in FILES_BY_YEAR.items():

    file_path = cfg["file"]

    print(f"Loading {year}...")

    try:
        df = pd.read_excel(file_path)
    except:
        fixed = repair_xlsx(file_path)
        df = pd.read_excel(fixed)

    df["YEAR"] = year

    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)

# =========================================================
# CLEANING
# =========================================================

df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.replace(" ", "_")
)

if "FECHA_ACCIDENTE" in df.columns:
    df["FECHA_ACCIDENTE"] = pd.to_datetime(
        df["FECHA_ACCIDENTE"],
        errors="coerce"
    )

if "HORA_ACCIDENTE" in df.columns:
    try:
        df["HOUR"] = pd.to_datetime(
            df["HORA_ACCIDENTE"].astype(str),
            errors="coerce"
        ).dt.hour
    except:
        pass

if "MES_1F" in df.columns:
    df["MONTH_NAME"] = df["MES_1F"].map(MONTHS)

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def savefig(name):
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{name}.png", dpi=160)
    plt.close()

# =========================================================
# BASIC SUMMARY
# =========================================================

summary = pd.DataFrame({
    "metric": [
        "total_accidents",
        "total_fatalities",
        "total_serious_injuries",
        "total_minor_injuries"
    ],
    "value": [
        len(df),
        df.get("TOTAL_MU30DF", pd.Series(dtype=float)).sum(),
        df.get("TOTAL_HG30DF", pd.Series(dtype=float)).sum(),
        df.get("TOTAL_HL30DF", pd.Series(dtype=float)).sum(),
    ]
})

summary.to_csv(TABLES_DIR / "summary.csv", index=False)

# =========================================================
# PLOT 1 - ACCIDENTS BY YEAR
# =========================================================

plt.figure(figsize=(10, 6))

year_counts = df["YEAR"].value_counts().sort_index()

sns.barplot(
    x=year_counts.index,
    y=year_counts.values
)

plt.title("Animal Accidents by Year")
plt.xlabel("Year")
plt.ylabel("Number of Accidents")

savefig("01_accidents_by_year")

# =========================================================
# PLOT 2 - MONTHLY EVOLUTION
# =========================================================

if "MES_1F" in df.columns:

    monthly = (
        df.groupby(["YEAR", "MES_1F"])
        .size()
        .reset_index(name="accidents")
    )

    plt.figure(figsize=(14, 7))

    sns.lineplot(
        data=monthly,
        x="MES_1F",
        y="accidents",
        hue="YEAR",
        marker="o"
    )

    plt.title("Monthly Evolution of Animal Accidents")
    plt.xlabel("Month")
    plt.ylabel("Accidents")

    savefig("02_monthly_evolution")

# =========================================================
# PLOT 3 - HOUR DISTRIBUTION
# =========================================================

if "HOUR" in df.columns:

    plt.figure(figsize=(14, 6))

    sns.histplot(
        data=df,
        x="HOUR",
        bins=24
    )

    plt.title("Distribution of Accidents by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Frequency")

    savefig("03_hour_distribution")

# =========================================================
# PLOT 4 - ANIMAL TYPE
# =========================================================

if "TIPO_ANIMAL_1F" in df.columns:

    animal_counts = (
        df["TIPO_ANIMAL_1F"]
        .value_counts()
        .head(15)
        .sort_values()
    )

    plt.figure(figsize=(12, 8))

    animal_counts.plot(kind="barh")

    plt.title("Top Animal Types Involved")
    plt.xlabel("Accidents")

    savefig("04_top_animals")

# =========================================================
# PLOT 5 - ROAD OWNERSHIP
# =========================================================

if "TITULARIDAD_VIA_2F" in df.columns:

    road_owner = (
        df["TITULARIDAD_VIA_2F"]
        .value_counts()
    )

    plt.figure(figsize=(10, 6))

    road_owner.plot(kind="pie", autopct="%1.1f%%")

    plt.title("Road Ownership Distribution")
    plt.ylabel("")

    savefig("05_road_ownership")

# =========================================================
# PLOT 6 - FATALITIES BY YEAR
# =========================================================

if "TOTAL_MU30DF" in df.columns:

    fatalities = (
        df.groupby("YEAR")["TOTAL_MU30DF"]
        .sum()
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=fatalities.index,
        y=fatalities.values
    )

    plt.title("Fatalities by Year")
    plt.xlabel("Year")
    plt.ylabel("Fatalities")

    savefig("06_fatalities_by_year")

# =========================================================
# PLOT 7 - ROAD TYPE
# =========================================================

if "TIPO_VIA_3F" in df.columns:

    road_type = (
        df["TIPO_VIA_3F"]
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=road_type.index.astype(str),
        y=road_type.values
    )

    plt.title("Road Type Distribution")
    plt.xlabel("Road Type")
    plt.ylabel("Accidents")

    savefig("07_road_type_distribution")

# =========================================================
# PLOT 8 - HEATMAP YEAR/MONTH
# =========================================================

if "MES_1F" in df.columns:

    heat = pd.crosstab(df["YEAR"], df["MES_1F"])

    plt.figure(figsize=(14, 5))

    sns.heatmap(
        heat,
        annot=True,
        fmt=".0f",
        cmap="Reds"
    )

    plt.title("Heatmap of Accidents by Year and Month")
    plt.xlabel("Month")
    plt.ylabel("Year")

    savefig("08_heatmap_year_month")

# =========================================================
# AUTOMATIC CONCLUSIONS
# =========================================================

report = []

report.append("# Automatic Conclusions")
report.append("")

report.append(f"- Total accidents analyzed: {len(df):,}")

if "TOTAL_MU30DF" in df.columns:
    report.append(
        f"- Total fatalities: {df['TOTAL_MU30DF'].sum():,.0f}"
    )

if "MES_1F" in df.columns:

    top_month = (
        df["MES_1F"]
        .value_counts()
        .idxmax()
    )

    report.append(
        f"- Highest accident month: {MONTHS.get(top_month, top_month)}"
    )

if "HOUR" in df.columns:

    top_hour = (
        df["HOUR"]
        .value_counts()
        .idxmax()
    )

    report.append(
        f"- Most dangerous hour: {top_hour}:00"
    )

if "TIPO_ANIMAL_1F" in df.columns:

    top_animal = (
        df["TIPO_ANIMAL_1F"]
        .value_counts()
        .idxmax()
    )

    report.append(
        f"- Most frequent animal category: {top_animal}"
    )

if "YEAR" in df.columns:

    yearly = df["YEAR"].value_counts()

    growth = (
        yearly.iloc[-1] - yearly.iloc[0]
    ) / yearly.iloc[0] * 100

    report.append(
        f"- Accident growth between first and last year: {growth:.2f}%"
    )

report.append("")
report.append("## General Interpretation")
report.append("")
report.append(
    "- Animal-related accidents tend to concentrate during specific seasonal periods."
)
report.append(
    "- Night and low-visibility hours usually present higher accident risk."
)
report.append(
    "- Some animal species appear much more frequently than others."
)
report.append(
    "- Comparative yearly analysis helps detect long-term trends."
)

(Path(OUTPUT_DIR) / "automatic_conclusions.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("")
print("ANALYSIS FINISHED")
print(f"Output folder: {OUTPUT_DIR.resolve()}")
print(f"Plots folder: {PLOTS_DIR.resolve()}")
print(f"Tables folder: {TABLES_DIR.resolve()}")
