"""SYNTHETIC DEMO DATA - FOR TESTING THE DASHBOARD ONLY.

This is randomly generated. It is NOT real weather, NOT real harvest records, and it
must never be used in the proposal, results, or defense as if it were real.
"""
import numpy as np
import pandas as pd


def make_demo(seed: int = 7, years: int = 8):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(f"{2024 - years}-01-01", "2023-12-31", freq="D")
    doy = dates.dayofyear.to_numpy()
    wet = 0.5 + 0.4 * np.sin((doy - 120) / 365 * 2 * np.pi)
    rain = np.where(rng.random(len(dates)) < wet * 0.6, rng.gamma(1.5, 9, len(dates)), 0.0)
    weather = pd.DataFrame(
        {
            "date": dates,
            "rainfall_mm": rain.round(1),
            "temp_max_c": (32 - 2 * wet + rng.normal(0, 1.2, len(dates))).round(1),
            "temp_min_c": (24 + rng.normal(0, 0.9, len(dates))).round(1),
            "humidity_pct": (75 + 12 * wet + rng.normal(0, 4, len(dates))).clip(40, 100).round(0),
            "wind_speed_kph": rng.gamma(3, 4, len(dates)).round(1),
        }
    )
    seasons = []
    for y in range(2024 - years, 2024):
        for label, month in [("A", 4), ("B", 10)]:
            seasons.append((f"{y}-{label}", pd.Timestamp(y, month, 15) - pd.Timedelta(days=110), pd.Timestamp(y, month, 15)))
    harvest = pd.DataFrame(seasons, columns=["season_id", "planting_date", "harvest_date"])
    window = weather.set_index("date")
    loss = []
    for _, s in harvest.iterrows():
        w = window.loc[s["harvest_date"] - pd.Timedelta(days=14): s["harvest_date"] - pd.Timedelta(days=1)]
        score = w["rainfall_mm"].sum() / 12 + w["wind_speed_kph"].max() / 6
        loss.append(max(0.0, score + rng.normal(0, 4)))
    harvest["variety"] = rng.choice(["Variety 1", "Variety 2"], len(harvest))
    harvest["area_ha"] = rng.uniform(0.5, 3.0, len(harvest)).round(2)
    harvest["loss_pct"] = np.round(loss, 1)
    return weather, harvest
