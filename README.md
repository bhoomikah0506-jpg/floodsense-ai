# FloodSense AI

AI-based early flood warning system.

- Random Forest model predicts flood risk (92.47% accuracy)
- Live dashboard with map
- ESP32 + ultrasonic sensor sends water-level readings
- Email alerts when a critical flood is predicted
- Gemini API writes a location-specific emergency response plan (traffic detour, police cordon, citizen advisory) inside each alert

## How to run
1. Go to the `floodsense` folder
2. Copy `.env.example` to `.env` and fill in your keys
3. `pip install -r requirements.txt`
4. `python -m uvicorn main:app --reload`
5. Open http://127.0.0.1:8000
