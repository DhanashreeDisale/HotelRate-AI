"""Data ingestion and cleaning pipeline for HotelRate AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "hotel_id",
    "hotel_name",
    "city",
    "check_in_date",
    "room_type",
    "room_price",
    "occupancy_percentage",
    "rooms_available",
    "rooms_sold",
    "competitor_flag",
]


def load_hotel_data(file_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw hotel pricing data from CSV and build an inspection summary."""
    df = pd.read_csv(file_path)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing_cols)}")

    missing_by_col = {col: int(count) for col, count in df.isna().sum().items()}
    inspection_summary: dict[str, Any] = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values_by_column": missing_by_col,
        "total_missing_values": int(sum(missing_by_col.values())),
        "duplicate_count": int(df.duplicated().sum()),
        "initial_records": df.head(5).copy(),
    }
    return df, inspection_summary


def _impute_room_prices(df: pd.DataFrame) -> tuple[pd.Series, int]:
    """Replace non-positive or missing room prices using group-median imputation."""
    prices = df["room_price"].copy()
    non_positive_mask = prices.notna() & (prices <= 0)
    non_positive_count = int(non_positive_mask.sum())
    prices = prices.mask(non_positive_mask, np.nan)

    missing_mask = prices.isna()
    if missing_mask.any():
        group_medians = df.assign(_valid_price=prices).groupby(["city", "room_type"])[
            "_valid_price"
        ].transform("median")
        prices = prices.fillna(group_medians)

        room_type_medians = df.assign(_valid_price=prices).groupby("room_type")[
            "_valid_price"
        ].transform("median")
        prices = prices.fillna(room_type_medians)

        overall_median = prices.median()
        if pd.notna(overall_median):
            prices = prices.fillna(overall_median)

    return prices.round(2), non_positive_count


def _clean_inventory_and_occupancy(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    """Validate room counts and impute/clip occupancy percentages into [0, 100]."""
    out = df.copy()

    # Ensure rooms_available is positive
    invalid_avail = out["rooms_available"].isna() | (out["rooms_available"] <= 0)
    if invalid_avail.any():
        median_avail = out.loc[~invalid_avail, "rooms_available"].median()
        out.loc[invalid_avail, "rooms_available"] = (
            median_avail if pd.notna(median_avail) else 100
        )
    out["rooms_available"] = out["rooms_available"].round().astype(int)

    # Track missing and out-of-range occupancy before fixing
    missing_occ_mask = out["occupancy_percentage"].isna()
    missing_occ_count = int(missing_occ_mask.sum())

    out_of_range_mask = out["occupancy_percentage"].notna() & (
        (out["occupancy_percentage"] < 0) | (out["occupancy_percentage"] > 100)
    )
    out_of_range_count = int(out_of_range_mask.sum())

    # Derive rooms_sold if missing while occupancy is valid
    missing_sold_mask = out["rooms_sold"].isna() & out["occupancy_percentage"].between(
        0, 100
    )
    out.loc[missing_sold_mask, "rooms_sold"] = (
        out.loc[missing_sold_mask, "rooms_available"]
        * out.loc[missing_sold_mask, "occupancy_percentage"]
        / 100.0
    ).round()

    # Clamp rooms_sold within [0, rooms_available]
    out["rooms_sold"] = (
        out["rooms_sold"].fillna(0).clip(lower=0, upper=out["rooms_available"])
    ).round().astype(int)

    # Recompute occupancy from rooms_sold / rooms_available for missing or invalid entries
    derived_occ = (out["rooms_sold"] / out["rooms_available"]) * 100.0
    needs_fix_mask = missing_occ_mask | out_of_range_mask
    out.loc[needs_fix_mask, "occupancy_percentage"] = derived_occ.loc[needs_fix_mask]

    # Fallback median if any occupancy is still NaN
    if out["occupancy_percentage"].isna().any():
        out["occupancy_percentage"] = out["occupancy_percentage"].fillna(
            out["occupancy_percentage"].median()
        )

    out["occupancy_percentage"] = (
        out["occupancy_percentage"].clip(lower=0.0, upper=100.0).round(2)
    )
    return out, missing_occ_count, out_of_range_count


def clean_hotel_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw hotel pricing data and return cleaned DataFrame plus audit report."""
    before_df = raw_df.copy()
    df = raw_df.copy()
    original_rows = int(len(df))
    initial_missing_total = int(df.isna().sum().sum())
    cleaning_steps: list[dict[str, Any]] = []

    # 1. Remove exact duplicate rows
    dup_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    cleaning_steps.append(
        {
            "step": "Remove Duplicate Records",
            "affected_count": dup_count,
            "explanation": (
                f"Removed {dup_count} exact duplicate row(s) so repeated records "
                "do not skew competitor averages or revenue totals."
            ),
        }
    )

    # 2. Standardize string columns
    for col in ["hotel_id", "hotel_name", "city", "room_type"]:
        df[col] = df[col].astype(str).str.strip()
    df["city"] = df["city"].str.title()
    df["room_type"] = df["room_type"].str.title()
    cleaning_steps.append(
        {
            "step": "Standardize Text Fields",
            "affected_count": int(len(df)),
            "explanation": (
                "Trimmed whitespace and normalized casing for city and room_type "
                "so competitor grouping matches reliably."
            ),
        }
    )

    # 3. Convert column data types
    df["check_in_date"] = pd.to_datetime(df["check_in_date"], errors="coerce")
    invalid_dates = int(df["check_in_date"].isna().sum())
    if invalid_dates > 0:
        df = df.dropna(subset=["check_in_date"]).reset_index(drop=True)
    df["check_in_date"] = df["check_in_date"].dt.strftime("%Y-%m-%d")

    numeric_cols = [
        "room_price",
        "occupancy_percentage",
        "rooms_available",
        "rooms_sold",
        "competitor_flag",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["competitor_flag"] = df["competitor_flag"].fillna(1).astype(int).clip(0, 1)

    cleaning_steps.append(
        {
            "step": "Convert Data Types",
            "affected_count": invalid_dates,
            "explanation": (
                "Parsed check_in_date to YYYY-MM-DD format and cast price, occupancy, "
                "room counts, and competitor_flag to numeric types."
            ),
        }
    )

    # 4. Handle invalid (<= 0) and missing room prices
    missing_price_count = int(df["room_price"].isna().sum())
    df["room_price"], non_positive_price_count = _impute_room_prices(df)
    cleaning_steps.append(
        {
            "step": "Validate & Impute Room Prices",
            "affected_count": missing_price_count + non_positive_price_count,
            "explanation": (
                f"Replaced {non_positive_price_count} non-positive price(s) and imputed "
                f"{missing_price_count} missing price(s) using median price by (city, room_type)."
            ),
        }
    )

    # 5. Validate occupancy (0-100) and handle missing values
    df, missing_occ_count, out_of_range_occ_count = _clean_inventory_and_occupancy(df)
    cleaning_steps.append(
        {
            "step": "Validate & Impute Occupancy",
            "affected_count": missing_occ_count + out_of_range_occ_count,
            "explanation": (
                f"Derived {missing_occ_count} missing occupancy value(s) from rooms_sold / rooms_available "
                f"and corrected {out_of_range_occ_count} out-of-range (<0 or >100) value(s)."
            ),
        }
    )

    # 6. Deduplicate logical primary key if any duplicates remained after cleaning
    key_dup_count = int(
        df.duplicated(subset=["hotel_id", "check_in_date", "room_type"]).sum()
    )
    if key_dup_count > 0:
        df = df.drop_duplicates(
            subset=["hotel_id", "check_in_date", "room_type"], keep="first"
        ).reset_index(drop=True)

    df = df.sort_values(
        by=["check_in_date", "room_type", "competitor_flag", "hotel_id"]
    ).reset_index(drop=True)

    cleaning_report: dict[str, Any] = {
        "original_rows": original_rows,
        "duplicates_removed": dup_count + key_dup_count,
        "initial_missing_values": initial_missing_total,
        "missing_values_handled": missing_price_count + missing_occ_count,
        "invalid_values_corrected": non_positive_price_count + out_of_range_occ_count,
        "final_rows": int(len(df)),
        "cleaning_steps": cleaning_steps,
        "before_df": before_df,
        "after_df": df.copy(),
    }
    return df, cleaning_report


if __name__ == "__main__":
    csv_path = Path(__file__).parent / "data" / "hotel_data.csv"
    raw_df, summary = load_hotel_data(csv_path)
    print("=== Module 1: Data Ingestion ===")
    print(f"Rows: {summary['row_count']}, Columns: {summary['column_count']}")
    print("Data types:", summary["dtypes"])
    print("Missing values:", summary["missing_values_by_column"])
    print("Duplicates:", summary["duplicate_count"])
    print("\nInitial 5 records:")
    print(summary["initial_records"])

    cleaned_df, report = clean_hotel_data(raw_df)
    print("\n=== Module 2: Data Cleaning ===")
    for item in report["cleaning_steps"]:
        print(f"- {item['step']} (affected: {item['affected_count']}): {item['explanation']}")
    print(f"Final cleaned rows: {report['final_rows']}")
    print(cleaned_df.head())
