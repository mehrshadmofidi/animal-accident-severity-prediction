import os
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

# Folder where your Excel files are located
INPUT_FOLDER = "."

# Output Excel file
OUTPUT_FILE = "all_years_combined_accidents_animals.xlsx"

# Years to combine
YEARS = [2022, 2023, 2024]

# File patterns
FILE_PATTERNS = {
    "merged_accidents_animals_scored": "{year}_merged_accidents_animals_scored.xlsx",
    "match_quality_summary": "{year}_match_quality_summary.xlsx",
    "unmatched_animal_records": "{year}_unmatched_animal_records.xlsx",
}


# ============================================================
# FUNCTIONS
# ============================================================

def read_excel_file(file_path, year):
    """
    Read an Excel file and add a year column.
    """
    print(f"Reading: {file_path}")

    df = pd.read_excel(file_path)

    # Add year column as first column
    if "year" not in df.columns:
        df.insert(0, "year", year)
    else:
        df["year"] = year

    return df


def combine_files_by_type(file_type, pattern):
    """
    Combine the same type of file across several years.
    """
    combined_dfs = []

    for year in YEARS:
        file_name = pattern.format(year=year)
        file_path = os.path.join(INPUT_FOLDER, file_name)

        if os.path.exists(file_path):
            df = read_excel_file(file_path, year)
            combined_dfs.append(df)
        else:
            print(f"WARNING: File not found: {file_path}")

    if combined_dfs:
        combined = pd.concat(combined_dfs, ignore_index=True)
    else:
        combined = pd.DataFrame()

    return combined


# ============================================================
# MAIN PROCESS
# ============================================================

def main():
    print("Starting yearly Excel combination...\n")

    combined_results = {}

    for file_type, pattern in FILE_PATTERNS.items():
        print(f"\nCombining file type: {file_type}")
        combined_results[file_type] = combine_files_by_type(file_type, pattern)

        print(
            f"Final shape for {file_type}: "
            f"{combined_results[file_type].shape[0]} rows, "
            f"{combined_results[file_type].shape[1]} columns"
        )

    # Save all combined datasets into one Excel file with several sheets
    output_path = os.path.join(INPUT_FOLDER, OUTPUT_FILE)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in combined_results.items():
            # Excel sheet names must be max 31 characters
            safe_sheet_name = sheet_name[:31]

            df.to_excel(writer, sheet_name=safe_sheet_name, index=False)

    print("\nProcess completed successfully.")
    print(f"Combined Excel saved as: {output_path}")

    print("\nSummary:")
    for file_type, df in combined_results.items():
        print(f"- {file_type}: {df.shape[0]} rows, {df.shape[1]} columns")


if __name__ == "__main__":
    main()