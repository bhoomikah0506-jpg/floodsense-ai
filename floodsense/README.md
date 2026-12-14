# FloodSense AI - Smart Flood Prediction and Early Warning System

## How to run (4 commands)
1. pip install -r requirements.txt
2. python generate_data.py        (Objective 1: makes and stores data in floodsense.db)
3. python train_model.py          (Objective 2: trains and compares models, saves flood_model.pkl)
4. python -m uvicorn main:app --reload   (Objective 3: dashboard + SMS alert)

Open http://127.0.0.1:8000 in Chrome. Click "Start heavy rain" to demo.
Use the search box above the map to add any place (needs internet). Click x on a card to remove a place.

## Files
| File | Objective | Job |
|---|---|---|
| simulator.py | 1 | Makes rainfall and water-depth readings |
| generate_data.py | 1 | Stores 12,000 readings in SQLite |
| features.py | 2 | Builds model inputs (lag depth, rate of rise, rain totals) |
| train_model.py | 2 | Trains Random Forest and Logistic Regression, saves best model and graphs |
| main.py | 3 | FastAPI server, /predict endpoint, live prediction, SMS trigger |
| alerts.py | 3 | Twilio SMS (simulated if no keys) |
| dashboard.html | 3 | Live map with current and predicted risk |
| .env.example | 3 | Copy to .env and add Twilio keys |

## Twilio (optional)
Copy .env.example to .env and fill the 4 values. Do not upload .env to GitHub.
