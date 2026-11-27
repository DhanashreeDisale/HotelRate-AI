"""SQLite storage and SQL analytical queries for HotelRate AI."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DB_PATH = Path(__file__).parent / "database" / "hotel_analysis.db"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS hotel_pricing (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hotel_id TEXT NOT NULL,
    hotel_name TEXT NOT NULL,
    city TEXT NOT NULL,
    check_in_date TEXT NOT NULL,
    room_type TEXT NOT NULL,
    room_price REAL NOT NULL CHECK (room_price > 0),
    occupancy_percentage REAL NOT NULL CHECK (occupancy_percentage BETWEEN 0 AND 100),
    rooms_available INTEGER NOT NULL CHECK (rooms_available > 0),
    rooms_sold INTEGER NOT NULL CHECK (rooms_sold >= 0),
    competitor_flag INTEGER NOT NULL CHECK (competitor_flag IN (0, 1)),
    UNIQUE (hotel_id, check_in_date, room_type)
);
"""

UPSERT_SQL = """
INSERT INTO hotel_pricing (
    hotel_id,
    hotel_name,
    city,
    check_in_date,
    room_type,
    room_price,
    occupancy_percentage,
    rooms_available,
    rooms_sold,
    competitor_flag
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(hotel_id, check_in_date, room_type) DO UPDATE SET
    hotel_name = excluded.hotel_name,
    city = excluded.city,
    room_price = excluded.room_price,
    occupancy_percentage = excluded.occupancy_percentage,
    rooms_available = excluded.rooms_available,
    rooms_sold = excluded.rooms_sold,
    competitor_flag = excluded.competitor_flag;
"""

SELECT_ALL_SQL = """
SELECT
    hotel_id,
    hotel_name,
    city,
    check_in_date,
    room_type,
    room_price,
    occupancy_percentage,
    rooms_available,
    rooms_sold,
    competitor_flag
FROM hotel_pricing
ORDER BY check_in_date ASC, room_type ASC, competitor_flag ASC, hotel_id ASC;
"""

HOTEL_SUMMARY_SQL = """
SELECT
    hotel_id,
    hotel_name,
    CASE WHEN competitor_flag = 0 THEN 'Primary Hotel' ELSE 'Competitor' END AS hotel_role,
    COUNT(*) AS records_count,
    ROUND(AVG(room_price), 2) AS avg_price,
    ROUND(MIN(room_price), 2) AS min_price,
    ROUND(MAX(room_price), 2) AS max_price,
    ROUND(AVG(occupancy_percentage), 2) AS avg_occupancy
FROM hotel_pricing
GROUP BY hotel_id, hotel_name, competitor_flag
ORDER BY competitor_flag ASC, avg_price DESC;
"""

COMPETITOR_ROOM_SUMMARY_SQL = """
SELECT
    city,
    check_in_date,
    room_type,
    COUNT(*) AS competitor_count,
    ROUND(AVG(room_price), 2) AS avg_competitor_price,
    ROUND(MIN(room_price), 2) AS min_competitor_price,
    ROUND(MAX(room_price), 2) AS max_competitor_price
FROM hotel_pricing
WHERE competitor_flag = 1
GROUP BY city, check_in_date, room_type
ORDER BY check_in_date ASC, room_type ASC;
"""

ABOVE_COMPETITOR_AVG_SQL = """
WITH competitor_avg AS (
    SELECT
        city,
        check_in_date,
        room_type,
        AVG(room_price) AS comp_avg_price
    FROM hotel_pricing
    WHERE competitor_flag = 1
    GROUP BY city, check_in_date, room_type
)
SELECT
    hp.hotel_id,
    hp.hotel_name,
    CASE WHEN hp.competitor_flag = 0 THEN 'Primary Hotel' ELSE 'Competitor' END AS hotel_role,
    hp.city,
    hp.check_in_date,
    hp.room_type,
    ROUND(hp.room_price, 2) AS room_price,
    ROUND(ca.comp_avg_price, 2) AS competitor_avg_price,
    ROUND(hp.room_price - ca.comp_avg_price, 2) AS amount_above_avg
FROM hotel_pricing hp
INNER JOIN competitor_avg ca
    ON hp.city = ca.city
    AND hp.check_in_date = ca.check_in_date
    AND hp.room_type = ca.room_type
WHERE hp.room_price > ca.comp_avg_price
ORDER BY amount_above_avg DESC;
"""


def init_database(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Create the SQLite database file and hotel_pricing table if needed."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()
    return path


def save_cleaned_data(
    cleaned_df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Upsert cleaned hotel records into SQLite without creating duplicates."""
    path = init_database(db_path)
    records = [
        (
            str(row.hotel_id),
            str(row.hotel_name),
            str(row.city),
            str(row.check_in_date),
            str(row.room_type),
            float(row.room_price),
            float(row.occupancy_percentage),
            int(row.rooms_available),
            int(row.rooms_sold),
            int(row.competitor_flag),
        )
        for row in cleaned_df.itertuples(index=False)
    ]

    with sqlite3.connect(path) as conn:
        conn.executemany(UPSERT_SQL, records)
        conn.commit()
        total_rows = conn.execute("SELECT COUNT(*) FROM hotel_pricing;").fetchone()[0]
    return int(total_rows)


def run_query(
    query: str,
    params: tuple[Any, ...] = (),
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Execute a SELECT query against SQLite and return results as a DataFrame."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_all_hotel_records(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Fetch all records from hotel_pricing."""
    return run_query(SELECT_ALL_SQL, db_path=db_path)


def get_hotel_summary_stats(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Run GROUP BY + AVG/MIN/MAX + ORDER BY query grouped by hotel."""
    return run_query(HOTEL_SUMMARY_SQL, db_path=db_path)


def get_competitor_room_summary(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Run WHERE + GROUP BY query summarizing competitor rates per city/date/room_type."""
    return run_query(COMPETITOR_ROOM_SUMMARY_SQL, db_path=db_path)


def get_hotels_above_competitor_avg(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Identify hotels charging above the competitor average in their segment."""
    return run_query(ABOVE_COMPETITOR_AVG_SQL, db_path=db_path)


if __name__ == "__main__":
    from data_processing import clean_hotel_data, load_hotel_data

    csv_path = Path(__file__).parent / "data" / "hotel_data.csv"
    raw_df, _ = load_hotel_data(csv_path)
    cleaned_df, _ = clean_hotel_data(raw_df)

    total_in_db = save_cleaned_data(cleaned_df)
    print("=== Module 6: SQLite Database ===")
    print(f"Database: {DEFAULT_DB_PATH}")
    print(f"Total rows stored (idempotent upsert): {total_in_db}")
    print("\nHotel-wise SQL Summary (AVG, MIN, MAX, GROUP BY, ORDER BY):")
    print(get_hotel_summary_stats().to_string(index=False))
    print("\nHotels Charging Above Competitor Average:")
    print(get_hotels_above_competitor_avg().to_string(index=False))
