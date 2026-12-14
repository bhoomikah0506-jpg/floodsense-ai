import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

FALLBACK = (
    "1. Traffic Detour: divert vehicles to the nearest alternate route. "
    "2. Police Cordoning: barricade both ends of the flooded stretch. "
    "3. Citizen Advisory: avoid the area and stay indoors until cleared."
)

def plan_for_alert(alert_text):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return FALLBACK

    prompt = (
        f"Flood alert: {alert_text}\n"
        "Write a short 3-step emergency response plan: traffic detour, "
        "police cordoning, and a citizen advisory message. Keep it under 80 words."
    )

    for attempt in range(3):
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            return response.text.replace("**", "").replace("*", "")
        except Exception as e:
            print(f"[GEMINI FAILED] attempt {attempt + 1}: {type(e).__name__}")
            time.sleep(2)

    return FALLBACK