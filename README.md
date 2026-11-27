# HotelRate AI – Hotel Competitor Pricing & Revenue Analyzer

A beginner-friendly Python prototype built for practical learning and interview preparation in hotel revenue management (inspired by **ZettaRMS** workflows).

HotelRate AI ingests raw hotel pricing data, cleans duplicates and missing/invalid values, persists the cleaned dataset in SQLite, computes key revenue KPIs (**ADR**, **RevPAR**, **Occupancy %**), benchmarks rates against competitors, and generates transparent **rule-based pricing recommendations** through an interactive **Streamlit + Plotly** dashboard.

> **Disclaimer:** This is an educational prototype using deterministic business rules — **not** a machine learning model or production revenue management system.

---

## Project Architecture & Structure

```text
HotelRate-AI/
│
├── data/
│   └── hotel_data.csv          # Sample hotel pricing dataset (with duplicates & missing/invalid values)
│
├── database/
│   └── hotel_analysis.db       # Auto-generated SQLite database storing cleaned records
│
├── data_processing.py          # Module 1 & 2: CSV ingestion, inspection, and data cleaning pipeline
├── analysis.py                 # Module 3, 4 & 5: Competitor analysis, ADR/RevPAR, and rule-based engine
├── database.py                 # Module 6: SQLite schema, idempotent upsert, and analytical SQL queries
├── app.py                      # Module 7: Interactive Streamlit + Plotly dashboard
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

### Responsibility of Each File

- **`data_processing.py`**: Loads `data/hotel_data.csv`, inspects shape/dtypes/missing values/duplicates, removes duplicates, normalizes text/dates, replaces non-positive prices and imputes missing prices via `(city, room_type)` medians, derives/validates occupancy percentages (`0–100%`), and outputs a before/after cleaning audit report.
- **`analysis.py`**: Computes hotel revenue metrics (**Room Revenue**, **ADR**, **RevPAR**, **Occupancy %**), benchmarks the primary hotel (`competitor_flag = 0`) against competitors (`competitor_flag = 1`) in the same city/date/room category, and runs the rule-based pricing recommendation engine.
- **`database.py`**: Manages `database/hotel_analysis.db` and the `hotel_pricing` table with a `UNIQUE(hotel_id, check_in_date, room_type)` constraint. Performs idempotent upserts (`ON CONFLICT DO UPDATE`) so repeated runs never duplicate rows, and demonstrates SQL `SELECT`, `WHERE`, `GROUP BY`, `ORDER BY`, `AVG()`, `MIN()`, `MAX()`, and a CTE query finding hotels priced above the competitor average.
- **`app.py`**: Connects all modules into a 5-section interactive Streamlit dashboard with Plotly charts and sidebar filters (`City`, `Check-in Date`, `Room Type`, plus optional CSV upload).

---

## Key Revenue Metrics Explained

- **Occupancy (%)**: `(Rooms Sold / Total Available Rooms) × 100`
- **ADR (Average Daily Rate)**: `Room Revenue / Rooms Sold`
- **RevPAR (Revenue Per Available Room)**: `Room Revenue / Total Available Rooms` (equivalently, `ADR × (Occupancy % / 100)`)

---

## Setup & Running Locally (Windows PowerShell)

1. **Navigate to the project directory:**
   ```powershell
   cd C:\Users\Dhanashree\.gemini\antigravity\scratch\HotelRate-AI
   ```

2. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(If creating from scratch: `python -m venv .venv` then activate and run `pip install -r requirements.txt`.)*

3. **Run individual modules (optional CLI verification):**
   ```powershell
   python data_processing.py
   python analysis.py
   python database.py
   ```

4. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```
   Open the local URL displayed in the terminal (typically `http://localhost:8501`).
