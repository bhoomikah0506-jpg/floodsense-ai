"""
simulator.py - makes practice rainfall and water-depth data.
Used by generate_data.py (training data) and main.py (live dashboard).
One step = 5 minutes.
"""
import math
import random

STEP_MINUTES = 5
HORIZON_STEPS = 6          # 6 steps x 5 min = predict 30 minutes ahead
WARNING_CM = 30            # depth at or above this = Warning
CRITICAL_CM = 60           # depth at or above this = Critical
RISK_LABELS = ["Normal", "Warning", "Critical"]

# You can change names and coordinates to match your own city.
LOCATIONS = [
    {"id": 0, "name": "Kukatpally Nala",   "lat": 17.4948, "lon": 78.3996, "gain": 1.55, "retain": 0.92, "rain_factor": 1.00},
    {"id": 1, "name": "Tank Bund",         "lat": 17.4239, "lon": 78.4738, "gain": 1.25, "retain": 0.93, "rain_factor": 0.95},
    {"id": 2, "name": "Mehdipatnam Underpass", "lat": 17.3950, "lon": 78.4400, "gain": 1.80, "retain": 0.90, "rain_factor": 1.10},
    {"id": 3, "name": "LB Nagar Junction", "lat": 17.3457, "lon": 78.5522, "gain": 1.05, "retain": 0.94, "rain_factor": 0.90},
]


def risk_class(depth_cm):
    """0 = Normal, 1 = Warning, 2 = Critical"""
    if depth_cm >= CRITICAL_CM:
        return 2
    if depth_cm >= WARNING_CM:
        return 1
    return 0


class Weather:
    """City-wide rain. Storms start at random and rise then fall like a bell."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.left = 0
        self.total = 1
        self.peak = 0.0
        self.forced = False      # True = keep a heavy storm going (demo button)

    def _start_storm(self, heavy):
        self.total = self.left = self.rng.randint(14, 30)
        self.peak = self.rng.uniform(7, 10) if heavy else self.rng.uniform(3, 10)

    def next_rain(self):
        if self.left <= 0:
            if self.forced:
                self._start_storm(heavy=True)
            elif self.rng.random() < 0.022:
                self._start_storm(heavy=False)
        if self.left > 0:
            phase = 1 - self.left / self.total
            rain = self.peak * math.sin(math.pi * phase) * self.rng.uniform(0.85, 1.15)
            self.left -= 1
            return round(max(rain, 0), 2)
        return round(max(self.rng.gauss(0.05, 0.06), 0), 2)


class LocationSim:
    """Water depth at one location. Depth rises a little AFTER rain (lag) and drains slowly."""

    def __init__(self, loc, seed=None):
        self.loc = loc
        self.rng = random.Random(seed)
        self.depth = 3.0
        self.rain1 = 0.0   # rain 1 step ago
        self.rain2 = 0.0   # rain 2 steps ago

    def local_rain(self, city_rain):
        return round(max(city_rain * self.loc["rain_factor"] + self.rng.gauss(0, 0.12), 0), 2)

    def step(self, rain_mm):
        inflow = 0.5 * self.rain1 + 0.5 * self.rain2
        self.depth = self.depth * self.loc["retain"] + self.loc["gain"] * inflow + self.rng.gauss(0, 0.3)
        self.depth = round(min(max(self.depth, 0.0), 150.0), 1)
        self.rain2, self.rain1 = self.rain1, rain_mm
        return self.depth
