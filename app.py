"""Streamlit dashboard for HotelRate AI - Competitor Pricing & Revenue Analyzer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import (
    add_revenue_metrics,
    analyze_competitor_prices,
    generate_pricing_recommendation,
)
from data_processing import clean_hotel_data, load_hotel_data
from database import (
    ABOVE_COMPETITOR_AVG_SQL,
    COMPETITOR_ROOM_SUMMARY_SQL,
    DEFAULT_DB_PATH,
    HOTEL_SUMMARY_SQL,
    get_all_hotel_records,
    get_competitor_room_summary,
    get_hotel_summary_stats,
    get_hotels_above_competitor_avg,
    save_cleaned_data,
)


DEFAULT_CSV_PATH = Path(__file__).parent / "data" / "hotel_data.csv"

st.set_page_config(
    page_title="HotelRate AI - Competitor Price Analyzer",
    page_icon="🏨",
    layout="wide",
)


def _format_inr(value: float) -> str:
    """Format numeric currency values in Indian Rupees."""
    return f"₹{value:,.0f}"


def _build_price_comparison_chart(
    hotel_comparison_df: pd.DataFrame,
    comp_avg_price: float,
) -> go.Figure:
    """Create a Plotly bar chart comparing primary hotel price against competitors."""
    fig = px.bar(
        hotel_comparison_df,
        x="hotel_name",
        y="room_price",
        color="role",
        text="room_price",
        color_discrete_map={
            "Primary Hotel": "#1f77b4",
            "Competitor": "#7f8c8d",
        },
        labels={
            "hotel_name": "Hotel",
            "room_price": "Room Price (₹)",
            "role": "Category",
        },
        title="Hotel-Wise Room Price Comparison",
    )
    fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
    fig.add_hline(
        y=comp_avg_price,
        line_dash="dash",
        line_color="#e67e22",
        annotation_text=f"Competitor Avg: ₹{comp_avg_price:,.0f}",
        annotation_position="top right",
    )
    fig.update_layout(
        yaxis_title="Room Price (₹)",
        xaxis_title="",
        legend_title="",
        margin=dict(t=50, b=20),
    )
    return fig


def _build_revenue_bar_chart(hotel_comparison_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing ADR and RevPAR across hotels."""
    melted = hotel_comparison_df.melt(
        id_vars=["hotel_name", "role"],
        value_vars=["adr", "revpar"],
        var_name="metric",
        value_name="amount",
    )
    melted["metric"] = melted["metric"].map({"adr": "ADR (₹)", "revpar": "RevPAR (₹)"})

    fig = px.bar(
        melted,
        x="hotel_name",
        y="amount",
        color="metric",
        barmode="group",
        text="amount",
        color_discrete_map={"ADR (₹)": "#2e86de", "RevPAR (₹)": "#10ac84"},
        labels={"hotel_name": "Hotel", "amount": "Amount (₹)", "metric": "Metric"},
        title="ADR vs RevPAR by Hotel",
    )
    fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
    fig.update_layout(xaxis_title="", legend_title="", margin=dict(t=50, b=20))
    return fig


def _build_price_occupancy_scatter(hotel_comparison_df: pd.DataFrame) -> go.Figure:
    """Create a scatter plot comparing Room Price vs Occupancy %."""
    fig = px.scatter(
        hotel_comparison_df,
        x="room_price",
        y="occupancy_percentage",
        size="room_revenue",
        color="role",
        hover_name="hotel_name",
        text="hotel_name",
        color_discrete_map={
            "Primary Hotel": "#1f77b4",
            "Competitor": "#e74c3c",
        },
        labels={
            "room_price": "Room Price (₹)",
            "occupancy_percentage": "Occupancy (%)",
            "role": "Category",
            "room_revenue": "Room Revenue (₹)",
        },
        title="Price vs Occupancy Positioning",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(yaxis_range=[0, 108], legend_title="", margin=dict(t=50, b=20))
    return fig


def main() -> None:
    st.title("🏨 HotelRate AI – Hotel Competitor Pricing & Revenue Analyzer")
    st.caption(
        "A learning prototype for hotel pricing intelligence, revenue KPIs (ADR, RevPAR), "
        "SQLite persistence, and rule-based pricing recommendations."
    )

    # Sidebar: Dataset input & filters
    st.sidebar.header("Configuration & Filters")
    uploaded_file = st.sidebar.file_uploader(
        "Upload custom hotel CSV (optional)",
        type=["csv"],
        help="Leave empty to use the built-in sample dataset (data/hotel_data.csv).",
    )

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        inspection = {
            "row_count": int(raw_df.shape[0]),
            "column_count": int(raw_df.shape[1]),
            "dtypes": {c: str(t) for c, t in raw_df.dtypes.items()},
            "missing_values_by_column": {c: int(v) for c, v in raw_df.isna().sum().items()},
            "duplicate_count": int(raw_df.duplicated().sum()),
        }
    else:
        raw_df, inspection = load_hotel_data(DEFAULT_CSV_PATH)

    cleaned_df, cleaning_report = clean_hotel_data(raw_df)
    total_db_rows = save_cleaned_data(cleaned_df, DEFAULT_DB_PATH)
    db_df = get_all_hotel_records(DEFAULT_DB_PATH)
    enriched_df = add_revenue_metrics(db_df)

    st.sidebar.success(f"SQLite synced: {total_db_rows} records in hotel_pricing")

    cities = sorted(enriched_df["city"].unique().tolist())
    selected_city = st.sidebar.selectbox("City", ["All"] + cities, index=1 if cities else 0)

    dates = sorted(enriched_df["check_in_date"].unique().tolist())
    selected_date = st.sidebar.selectbox(
        "Check-in Date", ["All"] + dates, index=1 if dates else 0
    )

    room_types = sorted(enriched_df["room_type"].unique().tolist())
    selected_room_type = st.sidebar.selectbox(
        "Room Type", ["All"] + room_types, index=1 if room_types else 0
    )

    analysis_result = analyze_competitor_prices(
        enriched_df,
        city=selected_city,
        check_in_date=selected_date,
        room_type=selected_room_type,
    )
    filtered_df = analysis_result["filtered_df"]

    # 1. Dashboard Overview
    st.header("1. Dashboard Overview")
    if filtered_df.empty:
        st.warning("No records match the selected filters. Try selecting 'All'.")
        return

    comp_only = filtered_df[filtered_df["competitor_flag"] == 1]
    avg_comp_price = float(comp_only["room_price"].mean()) if not comp_only.empty else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Hotels Analyzed", int(filtered_df["hotel_id"].nunique()))
    col2.metric("Average Hotel Room Price", _format_inr(float(filtered_df["room_price"].mean())))
    col3.metric(
        "Average Occupancy",
        f"{float(filtered_df['calculated_occupancy_pct'].mean()):.1f}%",
    )
    col4.metric(
        "Average Competitor Price",
        _format_inr(avg_comp_price) if not comp_only.empty else "N/A",
    )

    with st.expander("View Cleaned Hotel Records (Loaded from SQLite)", expanded=False):
        st.dataframe(filtered_df, width="stretch", hide_index=True)

    st.divider()

    # 2. Competitor Analysis
    st.header("2. Competitor Analysis")
    if not analysis_result["has_comparison"]:
        st.info(analysis_result["message"])
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Primary Hotel Price", _format_inr(analysis_result["primary_price"]))
        c2.metric(
            "Competitor Avg Price",
            _format_inr(analysis_result["competitor_avg_price"]),
        )
        c3.metric(
            "Lowest Competitor",
            _format_inr(analysis_result["competitor_min_price"]),
        )
        c4.metric(
            "Highest Competitor",
            _format_inr(analysis_result["competitor_max_price"]),
        )
        c5.metric(
            "Price vs Market Avg",
            _format_inr(analysis_result["price_difference"]),
            delta=f"{analysis_result['percentage_difference']:+.1f}%",
        )

        st.markdown(
            f"**Market Position (`{analysis_result['primary_hotel_name']}`):** "
            f"{analysis_result['market_position']}"
        )

        comparison_df = analysis_result["hotel_comparison_df"]
        st.plotly_chart(
            _build_price_comparison_chart(
                comparison_df, analysis_result["competitor_avg_price"]
            ),
            width="stretch",
        )

        display_cols = [
            "hotel_id",
            "hotel_name",
            "role",
            "room_price",
            "diff_from_comp_avg",
            "occupancy_percentage",
            "adr",
            "revpar",
            "room_revenue",
        ]
        st.dataframe(
            comparison_df[display_cols],
            width="stretch",
            hide_index=True,
        )

        st.divider()

        # 3. Revenue Analytics
        st.header("3. Revenue Analytics")
        p_metrics = analysis_result["primary_metrics"]
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Primary Hotel ADR", _format_inr(p_metrics["adr"]))
        r2.metric("Primary Hotel RevPAR", _format_inr(p_metrics["revpar"]))
        r3.metric("Primary Hotel Occupancy", f"{p_metrics['occupancy_percentage']:.1f}%")
        r4.metric("Primary Room Revenue", _format_inr(p_metrics["total_room_revenue"]))

        st.caption(
            "Formulas: **ADR** = Room Revenue / Rooms Sold | "
            "**Occupancy (%)** = (Rooms Sold / Available Rooms) × 100 | "
            "**RevPAR** = Room Revenue / Available Rooms = ADR × (Occupancy / 100)"
        )

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(_build_revenue_bar_chart(comparison_df), width="stretch")
        with chart_col2:
            st.plotly_chart(
                _build_price_occupancy_scatter(comparison_df), width="stretch"
            )

        st.divider()

        # 4. Pricing Recommendation
        st.header("4. Pricing Recommendation")
        rec = generate_pricing_recommendation(
            primary_price=analysis_result["primary_price"],
            comp_avg_price=analysis_result["competitor_avg_price"],
            occupancy_pct=analysis_result["primary_occupancy"],
        )

        rec_col1, rec_col2, rec_col3 = st.columns(3)
        rec_col1.metric("Primary Hotel Current Price", _format_inr(rec["current_price"]))
        rec_col2.metric("Market (Competitor) Average", _format_inr(rec["competitor_avg_price"]))
        rec_col3.metric("Primary Hotel Occupancy", f"{rec['occupancy_percentage']:.1f}%")

        action = rec["recommended_action"]
        if "Increase" in action:
            st.success(f"**Recommended Action:** {action}\n\n{rec['explanation']}")
        elif "Reduce" in action or "Reduction" in action:
            st.warning(f"**Recommended Action:** {action}\n\n{rec['explanation']}")
        else:
            st.info(f"**Recommended Action:** {action}\n\n{rec['explanation']}")

        st.caption(
            f"Engine Type: {rec['rule_type']}. Uses deterministic occupancy and competitor-price thresholds, not machine learning."
        )

    st.divider()

    # 5. Data Quality & SQLite Persistence
    st.header("5. Data Quality & SQLite Database")
    dq1, dq2, dq3, dq4, dq5 = st.columns(5)
    dq1.metric("Original Record Count", cleaning_report["original_rows"])
    dq2.metric("Duplicates Removed", cleaning_report["duplicates_removed"])
    dq3.metric("Missing Values Handled", cleaning_report["missing_values_handled"])
    dq4.metric("Invalid Values Fixed", cleaning_report["invalid_values_corrected"])
    dq5.metric("Final Cleaned Count", cleaning_report["final_rows"])

    steps_df = pd.DataFrame(cleaning_report["cleaning_steps"])
    st.dataframe(steps_df, width="stretch", hide_index=True)

    with st.expander("Compare Dataset Before vs After Cleaning", expanded=False):
        b_col, a_col = st.columns(2)
        with b_col:
            st.subheader(f"Before Cleaning ({cleaning_report['original_rows']} rows)")
            st.dataframe(cleaning_report["before_df"], width="stretch", hide_index=True)
        with a_col:
            st.subheader(f"After Cleaning ({cleaning_report['final_rows']} rows)")
            st.dataframe(cleaning_report["after_df"], width="stretch", hide_index=True)

    with st.expander("SQLite Analytical Queries (hotel_analysis.db)", expanded=False):
        st.subheader("Hotels Charging Above Competitor Average")
        st.code(ABOVE_COMPETITOR_AVG_SQL.strip(), language="sql")
        st.dataframe(
            get_hotels_above_competitor_avg(DEFAULT_DB_PATH),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Hotel-Wise Summary (GROUP BY, AVG, MIN, MAX, ORDER BY)")
        st.code(HOTEL_SUMMARY_SQL.strip(), language="sql")
        st.dataframe(
            get_hotel_summary_stats(DEFAULT_DB_PATH),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Competitor Segment Summary (WHERE, GROUP BY)")
        st.code(COMPETITOR_ROOM_SUMMARY_SQL.strip(), language="sql")
        st.dataframe(
            get_competitor_room_summary(DEFAULT_DB_PATH),
            width="stretch",
            hide_index=True,
        )


if __name__ == "__main__":
    main()
