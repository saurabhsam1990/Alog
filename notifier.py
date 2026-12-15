"""
notifier.py - sends alert messages (Telegram and/or SMS through Twilio).
Pure `requests`, no Streamlit, so it can be tested on its own.

Credentials come from Streamlit secrets (never put them in GitHub):
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
  TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM, ALERT_PHONE
"""
import requests

SECRET_KEYS = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TWILIO_ACCOUNT_SID",
               "TWILIO_AUTH_TOKEN", "TWILIO_FROM", "ALERT_PHONE"]


def configured_channels(cfg):
    out = []
    if cfg.get("TELEGRAM_BOT_TOKEN") and cfg.get("TELEGRAM_CHAT_ID"):
        out.append("Telegram")
    if all(cfg.get(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM", "ALERT_PHONE")):
        out.append("SMS (Twilio)")
    return out


def send_telegram(cfg, text):
    r = requests.post(f"https://api.telegram.org/bot{cfg['TELEGRAM_BOT_TOKEN']}/sendMessage",
                      data={"chat_id": cfg["TELEGRAM_CHAT_ID"], "text": text}, timeout=15)
    ok = r.status_code == 200 and bool(r.json().get("ok"))
    return ok, "sent" if ok else r.text[:200]


def send_twilio(cfg, text):
    sid = cfg["TWILIO_ACCOUNT_SID"]
    r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                      data={"From": cfg["TWILIO_FROM"], "To": cfg["ALERT_PHONE"], "Body": text[:300]},
                      auth=(sid, cfg["TWILIO_AUTH_TOKEN"]), timeout=15)
    ok = r.status_code in (200, 201)
    return ok, "sent" if ok else r.text[:200]


def send_all(cfg, text):
    """Sends to every configured channel. Returns [(channel, ok, message), ...]."""
    results = []
    for ch in configured_channels(cfg):
        try:
            ok, msg = send_telegram(cfg, text) if ch == "Telegram" else send_twilio(cfg, text)
        except Exception as e:
            ok, msg = False, str(e)[:200]
        results.append((ch, ok, msg))
    return results
