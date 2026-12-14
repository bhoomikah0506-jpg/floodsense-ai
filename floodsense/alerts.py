"""
alerts.py - OBJECTIVE 3 (part): send an alert when a Critical flood is predicted.
Channels (every channel you set up in .env is used):
  * WhatsApp (Twilio sandbox, free to try): TWILIO_ACCOUNT_SID + TWILIO_AUTH_TOKEN + TWILIO_WHATSAPP_FROM + WHATSAPP_TO
  * Email (free)      : EMAIL_SENDER + EMAIL_APP_PASSWORD + EMAIL_TO
  * Telegram (free)   : TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID
  * Twilio SMS (paid) : TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, ALERT_TO_NUMBER
If nothing is set, the alert is only SIMULATED (shown on the dashboard), so the demo still runs.
"""
import json
import os
import re
import smtplib
import urllib.parse
import urllib.request
from email.message import EmailMessage
from gemini_plan import plan_for_alert


def _email(message):
    sender = os.getenv("EMAIL_SENDER")
    password = (os.getenv("EMAIL_APP_PASSWORD") or "").replace(" ", "")
    to = [a.strip() for a in (os.getenv("EMAIL_TO") or "").split(",") if a.strip()]
    if not (sender and password and to):
        return None
    try:
        msg = EmailMessage()
        msg["Subject"] = "FloodSense ALERT: Critical flood predicted"
        msg["From"] = sender
        msg["To"] = ", ".join(to)
        msg.set_content(message + "\n\n- FloodSense AI, early flood warning system")
        host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        with smtplib.SMTP_SSL(host, int(os.getenv("SMTP_PORT", "465")), timeout=10) as server:
            server.login(sender, password)
            server.send_message(msg)
        return "sent (Email)"
    except Exception as exc:       # the error text is not shown, because it could contain secrets
        print(f"[EMAIL FAILED] {type(exc).__name__}")
        return f"failed (Email: {type(exc).__name__})"


def _twilio_error(exc):
    """Twilio error code and message. They contain no password or token."""
    code = getattr(exc, "code", None)
    text = getattr(exc, "msg", None) or str(exc)
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(text))      # remove colour codes
    first = " ".join(text.split())[:300]
    return code, first


def _wa(number):
    number = (number or "").replace(" ", "")
    if not number:
        return ""
    return number if number.startswith("whatsapp:") else "whatsapp:" + number


def _whatsapp(message):
    sid = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = _wa(os.getenv("TWILIO_WHATSAPP_FROM"))
    to_numbers = [_wa(n) for n in (os.getenv("WHATSAPP_TO") or "").split(",") if n.strip()]
    if not (sid and token and from_number and to_numbers):
        return None
    try:
        from twilio.rest import Client
        client = Client(sid, token)
        for to in to_numbers:
            client.messages.create(body=message, from_=from_number, to=to)
        return "sent (WhatsApp)"
    except Exception as exc:       # e.g. the phone has not joined the sandbox, or the 24 hour window ended
        code, text = _twilio_error(exc)
        print(f"[WHATSAPP FAILED] error {code}: {text}")
        return f"failed (WhatsApp, error {code})" if code else f"failed (WhatsApp, {type(exc).__name__})"


def _telegram(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        return None
    try:
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": message}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
        with urllib.request.urlopen(req, timeout=10) as r:
            ok = json.load(r).get("ok")
        return "sent (Telegram)" if ok else "failed (Telegram refused)"
    except Exception as exc:
        print(f"[TELEGRAM FAILED] {type(exc).__name__}")
        return f"failed (Telegram: {type(exc).__name__})"


def _twilio(message):
    sid = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_FROM_NUMBER")
    to_number = os.getenv("ALERT_TO_NUMBER")
    if not all([sid, token, from_number, to_number]):
        return None
    try:
        from twilio.rest import Client
        Client(sid, token).messages.create(body=message, from_=from_number, to=to_number)
        return "sent (SMS)"
    except Exception as exc:       # trial accounts can only send Twilio's own templates
        code, text = _twilio_error(exc)
        print(f"[SMS FAILED] error {code}: {text}")
        return f"failed (SMS, error {code})" if code else f"failed (SMS, {type(exc).__name__})"


def send_sms(message):
    message = message + "\n\nAI RESPONSE PLAN:\n" + plan_for_alert(message)
    results = [r for r in (_whatsapp(message), _email(message), _telegram(message), _twilio(message)) if r]
    if not results:
        print(f"[SIMULATED ALERT] {message}")
        return "simulated (no keys)"
    return ", ".join(results)