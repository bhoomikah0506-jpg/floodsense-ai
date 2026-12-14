"""
main.py - OBJECTIVE 3: live dashboard + prediction API + SMS alert.
Run:  python -m uvicorn main:app --reload
Open: http://127.0.0.1:8000

Data sources (per place):
  * Simulated rain + simulated water depth   (default, good for demos)
  * Live rain from Open-Meteo + simulated depth   (click "Rain: Simulated" on the dashboard)
  * Real water-level sensor (ESP32) posting to /api/sensor   (see the sensor folder)
"""
import asyncio
import hmac
import json
import os
import random
import sqlite3
import time
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import generate_data
import train_model
from alerts import send_sms
from features import FEATURES, add_features
from simulator import LOCATIONS, RISK_LABELS, LocationSim, Weather, risk_class

load_dotenv()
DB_PATH = generate_data.DB_PATH
TICK_SECONDS = float(os.getenv("TICK_SECONDS", "3"))                 # demo speed: one 5-minute step per 3 seconds
LIVE_TICK_SECONDS = float(os.getenv("LIVE_TICK_SECONDS", "300"))     # live rain: one real 5-minute step
ALERT_COOLDOWN = float(os.getenv("ALERT_COOLDOWN_SECONDS", "120"))   # max 1 SMS per place per 2 minutes
SENSOR_API_KEY = os.getenv("SENSOR_API_KEY", "")
SENSOR_STALE_SECONDS = float(os.getenv("SENSOR_STALE_SECONDS", "900"))  # sensor "offline" after 15 minutes
# The practice data uses very heavy storms (3-10 mm per 5 min). Real rain is lighter, so live rain is
# multiplied by this number to match the model's training range. It is an ASSUMPTION - tune it with real data.
RAIN_SCALE = float(os.getenv("RAIN_SCALE", "5"))
NEEDED_READINGS = 7
MAX_LOCATIONS = 12

weather = Weather()
model = None
state = {}                                   # live data per place id
alert_clock = {}                             # last SMS time per place
city_rain_hist = deque(maxlen=NEEDED_READINGS + 1)
id_counter = {"next": len(LOCATIONS)}
rain_mode = os.getenv("RAIN_MODE", "simulated").lower()
if rain_mode not in ("simulated", "live"):
    rain_mode = "simulated"
rain_cache = {}                              # place id -> last real rain (mm per hour)
live_status = {"ok": None}
last_tick = 0.0


def db():
    return sqlite3.connect(DB_PATH)


def make_state(loc):
    return {"loc": loc, "sim": LocationSim(loc), "recent": deque(maxlen=NEEDED_READINGS),
            "history": deque(maxlen=40), "ready": False, "depth": 0, "rain": 0, "rain_hr": None,
            "current": 0, "predicted": 0, "probs": [1, 0, 0], "sensor_time": None}


def mm_hr_to_model(mm_per_hour):
    """Real rain (mm per hour) -> the model's unit (mm per 5 minutes, scaled)."""
    return round(mm_per_hour / 12.0 * RAIN_SCALE, 2)


def fetch_rain_mm_hr(lat, lon):
    """Real current rain at a point from Open-Meteo (free, no key). Returns mm per hour."""
    url = ("https://api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f"
           "&current=precipitation&timezone=UTC" % (lat, lon))
    with urllib.request.urlopen(url, timeout=8) as r:
        data = json.load(r)
    cur = data["current"]
    seconds = cur.get("interval") or 900          # rain is the sum over the last "interval" seconds
    return max(float(cur["precipitation"]), 0.0) * 3600.0 / seconds


def fetch_all(places):
    """places = [(id, lat, lon)] -> {id: mm_per_hour or None}. Runs in a thread (network)."""
    out = {}
    for pid, lat, lon in places:
        try:
            out[pid] = fetch_rain_mm_hr(lat, lon)
        except Exception as exc:
            print(f"[LIVE RAIN] could not fetch for place {pid}: {exc}")
            out[pid] = None
    return out


def sensor_fresh(s):
    return s["sensor_time"] is not None and time.time() - s["sensor_time"] < SENSOR_STALE_SECONDS


def source_of(s):
    if s["sensor_time"] is not None:
        return "live sensor" if sensor_fresh(s) else "sensor offline"
    return "live rain" if (rain_mode == "live" and not weather.forced) else "simulated"


def predict_risk(recent):
    """recent = last readings of ONE place -> (class, probabilities)"""
    df = add_features(pd.DataFrame(recent))
    row = df.iloc[[-1]][FEATURES]
    probs = model.predict_proba(row)[0]
    by_class = {int(c): float(p) for c, p in zip(model.classes_, probs)}
    full = [round(by_class.get(i, 0.0), 3) for i in range(3)]
    return int(model.predict(row)[0]), full


def step_location(s, rain, conn=None, depth=None):
    """One step for one place. depth=None -> simulate it; otherwise use the real sensor depth."""
    loc = s["loc"]
    sim = s["sim"]
    if depth is None:
        depth = sim.step(rain)
    else:                                   # keep the simulator in line with the real reading
        sim.depth = depth
        sim.rain2, sim.rain1 = sim.rain1, rain
    s["recent"].append({"loc_id": loc["id"], "rain_mm": rain, "depth_cm": depth})
    s["history"].append(depth)
    current = risk_class(depth)
    predicted, probs = current, [0, 0, 0]
    ready = len(s["recent"]) >= NEEDED_READINGS
    if ready:
        predicted, probs = predict_risk(list(s["recent"]))
    s.update(depth=depth, rain=rain, current=current, predicted=predicted, probs=probs, ready=ready)
    if conn is None:          # warm-up of a newly added place: no saving, no SMS
        return
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    conn.execute("INSERT INTO live_readings VALUES (?,?,?,?,?,?,?)",
                 (loc["id"], loc["name"], now, rain, depth, RISK_LABELS[current], RISK_LABELS[predicted]))
    if ready and (predicted == 2 or current == 2) and time.time() - alert_clock.get(loc["id"], 0) > ALERT_COOLDOWN:
        alert_clock[loc["id"]] = time.time()
        if predicted == 2:
            msg = (f"FLOOD WARNING: Critical flood predicted at {loc['name']} in about 30 minutes. "
                   f"Water depth now {depth} cm. Avoid this area.")
        else:                                  # already critical now, even if the model sees it easing
            msg = (f"FLOOD ALERT: Water level is already Critical at {loc['name']}. "
                   f"Water depth now {depth} cm. Avoid this area.")
        conn.execute("INSERT INTO alerts VALUES (?,?,?,?)", (now, loc["name"], msg, send_sms(msg)))


def tick(live=False):
    """One time step for every place that does not have a fresh real sensor."""
    city_rain = weather.next_rain()
    city_rain_hist.append(city_rain)
    conn = db()
    for s in list(state.values()):
        if sensor_fresh(s):
            continue                      # a real sensor drives this place
        if live:
            real = rain_cache.get(s["loc"]["id"])
            s["rain_hr"] = real
            rain = mm_hr_to_model(real) if real is not None else 0.0
        else:
            s["rain_hr"] = None
            rain = s["sim"].local_rain(city_rain)
        step_location(s, rain, conn)
    conn.commit()
    conn.close()


async def loop():
    global last_tick
    while True:
        live = rain_mode == "live" and not weather.forced
        interval = LIVE_TICK_SECONDS if live else TICK_SECONDS
        if time.time() - last_tick >= interval:
            if live:
                places = [(s["loc"]["id"], s["loc"]["lat"], s["loc"]["lon"]) for s in state.values()]
                results = await asyncio.to_thread(fetch_all, places)
                for pid, value in results.items():
                    if value is not None:
                        rain_cache[pid] = value
                live_status["ok"] = any(v is not None for v in results.values())
            tick(live)
            last_tick = time.time()
        await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(app):
    global model
    if not os.path.exists(DB_PATH):
        generate_data.main()
    if not os.path.exists(train_model.MODEL_PATH):
        train_model.main()
    conn = db()
    generate_data.init_db(conn)
    conn.execute("DELETE FROM live_readings")
    conn.execute("DELETE FROM alerts")          # fresh alert list every time the project starts
    conn.commit()
    conn.close()
    model = joblib.load(train_model.MODEL_PATH)
    for loc in LOCATIONS:
        state[loc["id"]] = make_state(loc)
    for _ in range(NEEDED_READINGS + 1):   # warm-up so predictions are ready at start
        tick()
    task = asyncio.create_task(loop())
    yield
    task.cancel()


app = FastAPI(title="FloodSense AI", lifespan=lifespan)


def snapshot():
    out = []
    for s in list(state.values()):
        loc = s["loc"]
        out.append({
            "id": loc["id"], "name": loc["name"], "lat": loc["lat"], "lon": loc["lon"],
            "depth_cm": s["depth"], "rain_mm": s["rain"],
            "rain_mm_hr": None if s["rain_hr"] is None else round(s["rain_hr"], 2),
            "source": source_of(s),
            "current_risk": RISK_LABELS[s["current"]],
            "predicted_risk": RISK_LABELS[s["predicted"]],
            "probabilities": dict(zip(RISK_LABELS, s["probs"])),
            "history": list(s["history"]),
        })
    return out


# These are "async def" on purpose: they then run in the same thread as the live loop,
# so the data never changes in the middle of a time step.
@app.get("/")
async def dashboard():
    return FileResponse("dashboard.html")


@app.get("/predict")
async def predict():
    """Predicted flood risk (30 minutes ahead) for every monitored place."""
    return {"time": datetime.now().isoformat(timespec="seconds"), "predictions": snapshot()}


@app.get("/api/status")
async def status():
    return {"time": datetime.now().strftime("%H:%M:%S"), "storm": weather.forced,
            "raining": weather.left > 0, "rain_mode": rain_mode, "live_ok": live_status["ok"],
            "locations": snapshot()}


class Storm(BaseModel):
    on: bool


@app.post("/api/storm")
async def storm(body: Storm):
    """Demo button: keep a heavy simulated storm going (or stop it)."""
    weather.forced = body.on
    return {"storm": weather.forced}


class RainMode(BaseModel):
    mode: str = Field(pattern="^(simulated|live)$")


@app.post("/api/rain-mode")
async def set_rain_mode(body: RainMode):
    """Choose where rain comes from: simulated, or live from Open-Meteo."""
    global rain_mode, last_tick
    rain_mode = body.mode
    last_tick = 0.0                       # apply immediately
    return {"rain_mode": rain_mode}


class NewPlace(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


def find_existing(lat, lon):
    for s in state.values():
        if abs(s["loc"]["lat"] - lat) < 0.002 and abs(s["loc"]["lon"] - lon) < 0.002:
            return s["loc"]["id"]
    return None


@app.post("/api/locations")
async def add_location(body: NewPlace):
    """Start monitoring a searched place."""
    found = find_existing(body.lat, body.lon)
    if found is not None:
        return {"id": found, "existing": True}
    if len(state) >= MAX_LOCATIONS:
        raise HTTPException(400, f"You can monitor up to {MAX_LOCATIONS} places. Remove one first.")
    live = rain_mode == "live" and not weather.forced
    real = None
    if live:
        try:
            real = await asyncio.to_thread(fetch_rain_mm_hr, body.lat, body.lon)
        except Exception as exc:
            print(f"[LIVE RAIN] could not fetch for new place: {exc}")
    found = find_existing(body.lat, body.lon)         # another request may have added it meanwhile
    if found is not None:
        return {"id": found, "existing": True}
    if len(state) >= MAX_LOCATIONS:
        raise HTTPException(400, f"You can monitor up to {MAX_LOCATIONS} places. Remove one first.")
    rng = random.Random(f"{body.lat:.3f},{body.lon:.3f}")   # same place -> same behaviour
    loc = {"id": id_counter["next"], "name": body.name, "lat": body.lat, "lon": body.lon,
           "gain": round(rng.uniform(1.0, 1.9), 2), "retain": round(rng.uniform(0.90, 0.94), 2),
           "rain_factor": round(rng.uniform(0.9, 1.1), 2)}
    id_counter["next"] += 1
    s = make_state(loc)
    if live:
        rain_cache[loc["id"]] = real if real is not None else 0.0
        s["rain_hr"] = rain_cache[loc["id"]]
        # No past data for a new place, so assume the rain has been steady for the last 40 minutes.
        past = [mm_hr_to_model(rain_cache[loc["id"]])] * (NEEDED_READINGS + 1)
    else:
        past = [0.0] * (NEEDED_READINGS + 1 - len(city_rain_hist)) + list(city_rain_hist)
    for r in past:
        step_location(s, r)
    state[loc["id"]] = s
    return {"id": loc["id"], "existing": False}


@app.delete("/api/locations/{loc_id}")
async def remove_location(loc_id: int):
    if loc_id not in state:
        raise HTTPException(404, "Place not found")
    if len(state) <= 1:
        raise HTTPException(400, "Keep at least one place.")
    del state[loc_id]
    alert_clock.pop(loc_id, None)
    rain_cache.pop(loc_id, None)
    return {"removed": loc_id}


class SensorReading(BaseModel):
    location_id: int
    depth_cm: float = Field(ge=0, le=500)                 # water depth in cm
    rain_mm: float | None = Field(default=None, ge=0, le=200)   # optional rain gauge: real mm in last 5 min


@app.post("/api/sensor")
async def sensor_reading(body: SensorReading, x_api_key: str = Header(default="")):
    """A real water-level sensor (ESP32) sends one reading every 5 minutes."""
    if not SENSOR_API_KEY:
        raise HTTPException(503, "Sensor API is off. Set SENSOR_API_KEY in .env and restart.")
    if not hmac.compare_digest(x_api_key.encode(), SENSOR_API_KEY.encode()):
        raise HTTPException(401, "Wrong API key")
    s = state.get(body.location_id)
    if s is None:
        raise HTTPException(404, "Unknown location_id. Use the ID shown on the dashboard card.")
    first_reading = s["sensor_time"] is None or not sensor_fresh(s)
    if first_reading:                       # start from clean history, so simulated values do not mix in
        s["recent"].clear()
        s["history"].clear()
        s["sim"].rain1 = s["sim"].rain2 = 0.0
    depth_now = round(body.depth_cm, 1)
    if body.rain_mm is not None:
        rain, s["rain_hr"] = round(body.rain_mm * RAIN_SCALE, 2), None
    elif rain_mode == "live" and rain_cache.get(body.location_id) is not None:
        s["rain_hr"] = rain_cache[body.location_id]
        rain = mm_hr_to_model(s["rain_hr"])
    else:
        # No rain gauge: estimate the water coming in from how fast the depth rises (about 1.5 cm per unit).
        rise = 0.0 if first_reading else max(0.0, depth_now - s["depth"])
        rain, s["rain_hr"] = round(min(rise / 1.5, 10.0), 2), None
    conn = db()
    step_location(s, rain, conn, depth=depth_now)
    conn.commit()
    conn.close()
    s["sensor_time"] = time.time()
    return {"ok": True, "location": s["loc"]["name"], "current_risk": RISK_LABELS[s["current"]],
            "predicted_risk": RISK_LABELS[s["predicted"]], "ready": s["ready"]}


@app.get("/api/alerts")
async def alerts():
    conn = db()
    rows = conn.execute("SELECT timestamp, location, message, status FROM alerts ORDER BY rowid DESC LIMIT 8").fetchall()
    conn.close()
    return [{"time": r[0], "location": r[1], "message": r[2], "status": r[3]} for r in rows]
