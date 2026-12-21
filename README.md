
# Animal-Related Accident Severity Analysis in Spain

## Overview

An academic group project developed for the Big Data course
of the MSc in Artificial Intelligence for Connected Industry
at Universitat Politècnica de Catalunya (UPC), 2026.

The project explores animal-related traffic accidents in Spain
using multi-year traffic datasets and machine learning methods.

## Objectives

- Analyze temporal and geographical accident patterns.
- Integrate heterogeneous datasets using fuzzy record linkage.
- Investigate factors associated with accident severity.
- Compare multiclass machine learning models.

## Dataset

- Period: 2022–2024
- Merged records: 102,354
- Original features: 133
- Unique traffic accident identifiers across years: 34,739
- Source: Spanish DGT public traffic accident microdata

## Methodology

1. Data collection and preprocessing
2. Fuzzy record linkage
3. Exploratory data analysis
4. Feature engineering
5. Multiclass classification
6. Model evaluation and hyperparameter optimization

## Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost,
Matplotlib, Seaborn and Jupyter Notebook.

## Models

- Logistic Regression
- SGD Classifier
- Decision Tree
- Random Forest
- Extra Trees
- Gaussian Naive Bayes
- XGBoost

## Exploratory Data Analysis

The following visualizations were generated during the
original academic data exploration.

### Annual Accident Distribution

![Annual accidents](results/figures/01_accidents_by_year.png)

### Hourly Distribution

![Hourly distribution](results/figures/03_hour_distribution.png)

### Animal Species Distribution

![Animal species](results/figures/04_top_animals.png)

### Temporal Patterns

![Temporal patterns](results/figures/08_heatmap_year_month.png)

## Getting Started

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the main notebook in the `notebooks/` directory.

## Data Sources

The original datasets were obtained from the Spanish
Directorate-General for Traffic (DGT).

Data files are not included in this repository.
Refer to Section 1 of the original project notebook
for dataset sources, filenames and local preparation.

## Limitations and Future Work

The original academic implementation has preliminary results.

An ongoing methodological review identified:

- Potential target leakage from outcome-related features.
- Preprocessing performed before dataset splitting.
- Repeated traffic accident identifiers.
- Uncertainty in fuzzy record linkage.

Future work includes leakage-aware preprocessing pipelines,
record-linkage validation, temporal evaluation and Macro F1
assessment.

The historical performance metrics should not be interpreted
as independently validated predictive performance.

## Authors

- Mar Pedrejón
- Ana Maria Badea
- Mehrshad Mofidi

## Project Status

Academic project completed; methodological improvements
are under development.
