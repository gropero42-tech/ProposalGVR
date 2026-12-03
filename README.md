# AniAlert dashboard (Streamlit)

Data mining-based decision support dashboard for weather-related pre-harvest risk classification.
It has the six required modules: Data Exploration, Data Mining Analysis, Interactive Visualization,
Interpretation and Insights, Decision Support, Reporting.

## Run it (Windows, macOS, Linux)

1. Install Python 3.10 or newer.
2. Open a terminal in this folder and run:

       pip install -r requirements.txt
       streamlit run app.py

3. The dashboard opens in your browser (usually http://localhost:8501).

Tip: use a virtual environment (`python -m venv venv`, then activate it) so installs stay tidy.

## Your data (two CSV files)

Upload them in the sidebar. Header-only templates are in the `templates` folder. Dates are best written YYYY-MM-DD.

**Weather file, one row per day**

| column | meaning |
|---|---|
| date | day of the record |
| rainfall_mm | daily rainfall |
| temp_max_c, temp_min_c | daily temperatures |
| humidity_pct | relative humidity |
| wind_speed_kph | wind speed |

**Harvest file, one row per cropping season**

| column | required | meaning |
|---|---|---|
| season_id | yes | unique name, e.g. 2022-wet |
| planting_date, harvest_date | yes | dates |
| risk_label | one of these two | low, moderate, or high, as agreed with the agriculture office |
| loss_pct | one of these two | recorded crop loss; the sidebar cut-offs turn it into low / moderate / high |
| variety, area_ha | no | extra filters |

The classification needs several seasons per risk level (at least 2 per level, and more is much better).
The app tells you when there is not enough data.

## Data loading order

1. Files uploaded in the sidebar
2. `data/weather.csv` and `data/harvest.csv`, if both exist (put your real files here to skip uploading)
3. Synthetic demo data (the demo box is ticked by default)

## Demo mode

With nothing uploaded and no files in `data`, the app loads randomly generated numbers so you can test the screens.
It is not real data. Never use demo results in the proposal or the defense.

## Files

- `app.py`: the dashboard screens
- `pipeline.py`: cleaning, features, classification, clustering (no Streamlit code)
- `demo_data.py`: synthetic data for testing only
