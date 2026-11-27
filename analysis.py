"""Competitor pricing analysis, revenue metrics, and rule-based pricing engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def add_revenue_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Room Revenue, Occupancy %, ADR, and RevPAR consistently for each row."""
    out = df.copy()
    out["room_revenue"] = (out["room_price"] * out["rooms_sold"]).round(2)

    out["calculated_occupancy_pct"] = np.where(
        out["rooms_available"] > 0,
        (out["rooms_sold"] / out["rooms_available"]) * 100.0,
        0.0,
    ).round(2)

    occupancy_decimal = out["calculated_occupancy_pct"] / 100.0
    out["adr"] = np.where(
        out["rooms_sold"] > 0,
        out["room_revenue"] / out["rooms_sold"],
        0.0,
    ).round(2)

    # RevPAR = Room Revenue / Available Rooms = ADR * Occupancy Rate (decimal)
    out["revpar"] = np.where(
        out["rooms_available"] > 0,
        out["adr"] * occupancy_decimal,
        0.0,
    ).round(2)

    out["role"] = np.where(out["competitor_flag"] == 0, "Primary Hotel", "Competitor")
    return out


def summarize_revenue_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Calculate portfolio-level Room Revenue, ADR, RevPAR, and Occupancy %."""
    enriched = add_revenue_metrics(df) if "room_revenue" not in df.columns else df

    total_available = float(enriched["rooms_available"].sum())
    total_sold = float(enriched["rooms_sold"].sum())
    total_revenue = float(enriched["room_revenue"].sum())

    occupancy_pct = (total_sold / total_available * 100.0) if total_available > 0 else 0.0
    adr = (total_revenue / total_sold) if total_sold > 0 else 0.0
    revpar = adr * (occupancy_pct / 100.0)

    return {
        "total_room_revenue": round(total_revenue, 2),
        "total_rooms_available": int(total_available),
        "total_rooms_sold": int(total_sold),
        "occupancy_percentage": round(occupancy_pct, 2),
        "adr": round(adr, 2),
        "revpar": round(revpar, 2),
    }


def _classify_market_position(pct_diff: float, threshold: float = 3.0) -> str:
    """Classify primary hotel's price position relative to competitor average."""
    if pct_diff > threshold:
        return "More expensive than competitors"
    if pct_diff < -threshold:
        return "Cheaper than competitors"
    return "Approximately at market average"


def analyze_competitor_prices(
    df: pd.DataFrame,
    city: str | None = None,
    check_in_date: str | None = None,
    room_type: str | None = None,
) -> dict[str, Any]:
    """Compare the primary hotel's price against competitor prices in the selected slice."""
    filtered = add_revenue_metrics(df)

    if city and city != "All":
        filtered = filtered[filtered["city"] == city]
    if check_in_date and check_in_date != "All":
        filtered = filtered[filtered["check_in_date"] == check_in_date]
    if room_type and room_type != "All":
        filtered = filtered[filtered["room_type"] == room_type]

    primary_df = filtered[filtered["competitor_flag"] == 0]
    competitor_df = filtered[filtered["competitor_flag"] == 1]

    if primary_df.empty or competitor_df.empty:
        return {
            "has_comparison": False,
            "filtered_df": filtered,
            "message": "Need both primary hotel and competitor records in the selected filter.",
        }

    primary_name = str(primary_df["hotel_name"].iloc[0])
    primary_price = round(float(primary_df["room_price"].mean()), 2)
    primary_occupancy = round(float(primary_df["calculated_occupancy_pct"].mean()), 2)

    comp_avg = round(float(competitor_df["room_price"].mean()), 2)
    comp_min = round(float(competitor_df["room_price"].min()), 2)
    comp_max = round(float(competitor_df["room_price"].max()), 2)

    price_diff = round(primary_price - comp_avg, 2)
    pct_diff = round((price_diff / comp_avg) * 100.0, 2) if comp_avg > 0 else 0.0
    market_position = _classify_market_position(pct_diff)

    hotel_comparison = (
        filtered.groupby(["hotel_id", "hotel_name", "role", "competitor_flag"], as_index=False)
        .agg(
            room_price=("room_price", "mean"),
            occupancy_percentage=("calculated_occupancy_pct", "mean"),
            rooms_available=("rooms_available", "sum"),
            rooms_sold=("rooms_sold", "sum"),
            room_revenue=("room_revenue", "sum"),
        )
        .sort_values(by=["competitor_flag", "room_price"], ascending=[True, True])
        .reset_index(drop=True)
    )
    hotel_comparison["adr"] = np.where(
        hotel_comparison["rooms_sold"] > 0,
        hotel_comparison["room_revenue"] / hotel_comparison["rooms_sold"],
        0.0,
    ).round(2)
    hotel_comparison["revpar"] = np.where(
        hotel_comparison["rooms_available"] > 0,
        hotel_comparison["room_revenue"] / hotel_comparison["rooms_available"],
        0.0,
    ).round(2)
    hotel_comparison["room_price"] = hotel_comparison["room_price"].round(2)
    hotel_comparison["occupancy_percentage"] = hotel_comparison["occupancy_percentage"].round(2)
    hotel_comparison["diff_from_comp_avg"] = (
        hotel_comparison["room_price"] - comp_avg
    ).round(2)

    return {
        "has_comparison": True,
        "primary_hotel_name": primary_name,
        "primary_price": primary_price,
        "primary_occupancy": primary_occupancy,
        "competitor_avg_price": comp_avg,
        "competitor_min_price": comp_min,
        "competitor_max_price": comp_max,
        "price_difference": price_diff,
        "percentage_difference": pct_diff,
        "market_position": market_position,
        "filtered_df": filtered,
        "hotel_comparison_df": hotel_comparison,
        "primary_metrics": summarize_revenue_metrics(primary_df),
        "competitor_metrics": summarize_revenue_metrics(competitor_df),
        "overall_metrics": summarize_revenue_metrics(filtered),
    }


def generate_pricing_recommendation(
    primary_price: float,
    comp_avg_price: float,
    occupancy_pct: float,
) -> dict[str, Any]:
    """Generate a transparent, rule-based pricing recommendation (non-ML prototype)."""
    if comp_avg_price <= 0:
        return {
            "current_price": round(primary_price, 2),
            "competitor_avg_price": round(comp_avg_price, 2),
            "occupancy_percentage": round(occupancy_pct, 2),
            "recommended_action": "Insufficient Competitor Data",
            "explanation": "Competitor average price is unavailable to benchmark against.",
            "rule_type": "Rule-Based Prototype (Non-ML)",
        }

    price_ratio = primary_price / comp_avg_price

    if occupancy_pct > 85.0 and primary_price < comp_avg_price:
        action = "Increase Room Price"
        explanation = (
            f"Occupancy is high ({occupancy_pct:.1f}% > 85%) while the current rate "
            f"(₹{primary_price:,.0f}) is below the competitor average (₹{comp_avg_price:,.0f}). "
            "Strong demand gives room to raise rates and capture higher ADR and RevPAR."
        )
    elif price_ratio > 1.10 and occupancy_pct < 65.0:
        action = "Review / Reduce Room Price"
        explanation = (
            f"The current rate (₹{primary_price:,.0f}) is more than 10% above the competitor "
            f"average (₹{comp_avg_price:,.0f}), and occupancy is soft ({occupancy_pct:.1f}% < 65%). "
            "Consider lowering the price closer to market average to improve bookings."
        )
    elif occupancy_pct < 50.0:
        action = "Consider Price Reduction"
        explanation = (
            f"Occupancy is low ({occupancy_pct:.1f}% < 50%), signaling weak demand. "
            "A targeted price reduction or promotional offer can help boost room sales and RevPAR."
        )
    elif occupancy_pct >= 90.0 and primary_price >= comp_avg_price:
        action = "Maintain or Slightly Increase Price"
        explanation = (
            f"Occupancy is very strong ({occupancy_pct:.1f}% >= 90%) even while priced at or above "
            f"competitors (₹{primary_price:,.0f} vs ₹{comp_avg_price:,.0f}). "
            "Maintain current pricing or test a modest rate increase."
        )
    else:
        action = "Maintain Current Price"
        explanation = (
            f"Occupancy ({occupancy_pct:.1f}%) and room rate (₹{primary_price:,.0f}) are well "
            f"balanced against the competitor average (₹{comp_avg_price:,.0f}). No immediate change needed."
        )

    return {
        "current_price": round(primary_price, 2),
        "competitor_avg_price": round(comp_avg_price, 2),
        "occupancy_percentage": round(occupancy_pct, 2),
        "recommended_action": action,
        "explanation": explanation,
        "rule_type": "Rule-Based Prototype (Non-ML)",
    }


if __name__ == "__main__":
    from pathlib import Path
    from data_processing import clean_hotel_data, load_hotel_data

    csv_path = Path(__file__).parent / "data" / "hotel_data.csv"
    raw_df, _ = load_hotel_data(csv_path)
    cleaned_df, _ = clean_hotel_data(raw_df)

    result = analyze_competitor_prices(
        cleaned_df, city="Pune", check_in_date="2026-12-01", room_type="Deluxe"
    )
    print("=== Module 3 & 4: Competitor & Revenue Analysis (2026-12-01 | Deluxe) ===")
    print(f"Primary Hotel: {result['primary_hotel_name']}")
    print(f"Primary Price: ₹{result['primary_price']:,.2f}")
    print(f"Competitor Avg: ₹{result['competitor_avg_price']:,.2f} (Min: ₹{result['competitor_min_price']:,.2f}, Max: ₹{result['competitor_max_price']:,.2f})")
    print(f"Position: {result['market_position']} ({result['percentage_difference']:+.2f}%)")
    print("Primary Metrics:", result["primary_metrics"])

    rec = generate_pricing_recommendation(
        result["primary_price"],
        result["competitor_avg_price"],
        result["primary_occupancy"],
    )
    print("\n=== Module 5: Pricing Recommendation ===")
    print(f"Action: {rec['recommended_action']}")
    print(f"Reason: {rec['explanation']}")
