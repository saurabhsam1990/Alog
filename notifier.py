"""
notifier.py - sends alert messages (Telegram and/or SMS through Twilio).
Pure `requests`, no Streamlit, so it can be tested on its own.

Credentials come from Streamlit secrets (never put them in GitHub):
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID   (one or several ids, comma separated; a group id starts with -)
  TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM, ALERT_PHONE
"""
import re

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


def _ids(value):
    """'123, -100456 ; @mychannel' (or a TOML list) -> ['123', '-100456', '@mychannel']"""
    return re.findall(r"-?\d+|@\w+", str(value))


def telegram_chats(cfg):
    return _ids(cfg.get("TELEGRAM_CHAT_ID", ""))


def phone_numbers(cfg):
    return re.findall(r"\+?\d{8,15}", str(cfg.get("ALERT_PHONE", "")))


def send_telegram(cfg, text):
    """Sends to EVERY chat id (a person, a group, or a channel)."""
    chats = telegram_chats(cfg)
    failed = []
    for chat in chats:
        try:
            r = requests.post(f"https://api.telegram.org/bot{cfg['TELEGRAM_BOT_TOKEN']}/sendMessage",
                              data={"chat_id": chat, "text": text}, timeout=15)
            if not (r.status_code == 200 and r.json().get("ok")):
                failed.append(f"{chat}: {r.text[:120]}")
        except Exception as e:
            failed.append(f"{chat}: {str(e)[:80]}")
    if failed:
        return False, f"sent to {len(chats) - len(failed)}/{len(chats)}; failed -> " + " | ".join(failed)
    return True, f"sent to {len(chats)} chat(s)"


def send_twilio(cfg, text):
    sid = cfg["TWILIO_ACCOUNT_SID"]
    numbers = phone_numbers(cfg)
    failed = []
    for to in numbers:
        try:
            r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                              data={"From": cfg["TWILIO_FROM"], "To": to, "Body": text[:300]},
                              auth=(sid, cfg["TWILIO_AUTH_TOKEN"]), timeout=15)
            if r.status_code not in (200, 201):
                failed.append(f"{to}: {r.text[:120]}")
        except Exception as e:
            failed.append(f"{to}: {str(e)[:80]}")
    if failed:
        return False, f"sent to {len(numbers) - len(failed)}/{len(numbers)}; failed -> " + " | ".join(failed)
    return True, f"sent to {len(numbers)} number(s)"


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
