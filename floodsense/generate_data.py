"""
generate_data.py - OBJECTIVE 1: collect and store rainfall and water-depth readings.
Makes practice data for 4 locations and saves it in SQLite (floodsense.db).
Run:  python generate_data.py
"""
import sqlite3
from datetime import datetime, timedelta

import pandas as pd

from simulator import LOCATIONS, STEP_MINUTES, LocationSim, Weather

DB_PATH = "floodsense.db"
STEPS = 3000          # 3000 steps x 4 locations = 12,000 rows (about 10 days of data)


def init_db(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS readings (
            loc_id INTEGER, location TEXT, step INTEGER, timestamp TEXT,
            rain_mm REAL, depth_cm REAL
        );
        CREATE TABLE IF NOT EXISTS live_readings (
            loc_id INTEGER, location TEXT, timestamp TEXT,
            rain_mm REAL, depth_cm REAL, current_risk TEXT, predicted_risk TEXT
        );
        CREATE TABLE IF NOT EXISTS alerts (
            timestamp TEXT, location TEXT, message TEXT, status TEXT
        );
        """
    )


def main(seed=42):
    weather = Weather(seed=seed)
    sims = [LocationSim(loc, seed=seed + loc["id"]) for loc in LOCATIONS]
    start = datetime(2026, 6, 1, 0, 0)
    rows = []
    for step in range(STEPS):
        city_rain = weather.next_rain()
        ts = (start + timedelta(minutes=STEP_MINUTES * step)).isoformat(sep=" ")
        for sim in sims:
            rain = sim.local_rain(city_rain)
            depth = sim.step(rain)
            rows.append((sim.loc["id"], sim.loc["name"], step, ts, rain, depth))

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    conn.execute("DELETE FROM readings")
    conn.executemany("INSERT INTO readings VALUES (?,?,?,?,?,?)", rows)
    conn.commit()
    df = pd.read_sql("SELECT depth_cm FROM readings", conn)
    conn.close()
    print(f"Saved {len(rows)} readings to {DB_PATH}")
    print(f"Depth range: {df.depth_cm.min():.1f} to {df.depth_cm.max():.1f} cm")


if __name__ == "__main__":
    main()
