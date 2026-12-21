import os
import sqlite3
import time
from fastapi import FastAPI
from pydantic import BaseModel, Field
import numpy as np
import requests
from sklearn.ensemble import RandomForestClassifier

DB_PATH = "telemetry.db"
COOLDOWN_SECONDS = 300  # 5 دقائق لمنع تكرار رسائل الواتساب لنفس الجهاز

WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.getenv("PHONE_NUMBER_ID", "")
TARGET_PHONE = os.getenv("TARGET_PHONE", "")  # مثال: 2189XXXXXXXX بدون +

app = FastAPI(title="IoT Predictive Maintenance Server")


# 1) تهيئة قاعدة بيانات SQLite لحفظ القراءات والتنبيهات
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL,
                vibration REAL NOT NULL,
                fault_predicted INTEGER NOT NULL,
                risk_probability REAL NOT NULL,
                whatsapp_sent INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alert_state (
                device_id TEXT PRIMARY KEY,
                last_alert_at REAL NOT NULL
            )
            """
        )
        conn.commit()


# 2) تدريب نموذج أولي للتنبؤ بالعطل (يُفضّل استبداله ببيانات CSV حقيقية لاحقاً)
def build_model() -> RandomForestClassifier:
    X_train = np.array([
        [30, 10], [35, 250], [40, 600], [42, 1200], [44, 2200],
        [65, 3400], [72, 3800], [80, 4000], [88, 4095], [55, 3900],
    ])
    y_train = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    clf = RandomForestClassifier(n_estimators=80, random_state=42)
    clf.fit(X_train, y_train)
    return clf


model = build_model()
init_db()


class SensorReading(BaseModel):
    device_id: str = Field(default="ESP32-01")
    temperature: float
    humidity: float | None = None
    vibration: float


def can_send_whatsapp(device_id: str, now: float) -> tuple[bool, int]:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT last_alert_at FROM alert_state WHERE device_id = ?",
            (device_id,),
        ).fetchone()

    if row is None:
        return True, 0

    elapsed = now - float(row[0])
    if elapsed >= COOLDOWN_SECONDS:
        return True, 0

    return False, int(COOLDOWN_SECONDS - elapsed)


def record_alert_sent(device_id: str, now: float) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO alert_state (device_id, last_alert_at)
            VALUES (?, ?)
            ON CONFLICT(device_id) DO UPDATE SET last_alert_at = excluded.last_alert_at
            """,
            (device_id, now),
        )
        conn.commit()


def send_whatsapp_alert(message: str) -> tuple[bool, int | None, str]:
    if not (WHATSAPP_TOKEN and PHONE_NUMBER_ID and TARGET_PHONE):
        return False, None, "missing_whatsapp_env_vars"

    url = f"https://graph.facebook.com/v21.0/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": TARGET_PHONE,
        "type": "text",
        "text": {"body": message},
    }

    try:
        res = requests.post(url, headers=headers, json=payload, timeout=10)
        ok = 200 <= res.status_code < 300
        return ok, res.status_code, res.text[:200]
    except requests.RequestException as exc:
        return False, None, str(exc)


@app.post("/telemetry")
def receive_telemetry(reading: SensorReading):
    now = time.time()
    features = np.array([[reading.temperature, reading.vibration]])
    prediction = int(model.predict(features)[0])
    risk_prob = float(model.predict_proba(features)[0][1])

    is_fault = (prediction == 1) or (risk_prob >= 0.75)
    whatsapp_sent = False
    wa_status = None
    wa_detail = "no_fault"
    remaining_cooldown = 0

    if is_fault:
        allowed, remaining_cooldown = can_send_whatsapp(reading.device_id, now)
        if allowed:
            hum_line = (
                f"الرطوبة: {reading.humidity}%\n"
                if reading.humidity is not None
                else ""
            )
            msg = (
                f"⚠️ تنبيه صيانة استباقية\n"
                f"الجهاز: {reading.device_id}\n"
                f"الحرارة: {reading.temperature}°C\n"
                f"{hum_line}"
                f"الاهتزاز: {reading.vibration}\n"
                f"احتمالية العطل: {risk_prob:.0%}"
            )
            ok, status_code, detail = send_whatsapp_alert(msg)
            wa_status = status_code
            wa_detail = detail
            if ok:
                whatsapp_sent = True
                record_alert_sent(reading.device_id, now)
        else:
            wa_detail = f"cooldown_active_retry_in_{remaining_cooldown}s"

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO readings (
                device_id, temperature, humidity, vibration,
                fault_predicted, risk_probability, whatsapp_sent, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                reading.device_id,
                reading.temperature,
                reading.humidity,
                reading.vibration,
                int(is_fault),
                round(risk_prob, 4),
                int(whatsapp_sent),
                now,
            ),
        )
        conn.commit()

    return {
        "device_id": reading.device_id,
        "fault_predicted": is_fault,
        "risk_probability": round(risk_prob, 3),
        "whatsapp_alert_sent": whatsapp_sent,
        "whatsapp_status": wa_status,
        "cooldown_remaining_sec": remaining_cooldown,
        "detail": wa_detail,
    }


@app.get("/readings")
def list_readings(limit: int = 20):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, device_id, temperature, humidity, vibration,
                   fault_predicted, risk_probability, whatsapp_sent, created_at
            FROM readings
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": r[0],
            "device_id": r[1],
            "temperature": r[2],
            "humidity": r[3],
            "vibration": r[4],
            "fault_predicted": bool(r[5]),
            "risk_probability": r[6],
            "whatsapp_sent": bool(r[7]),
            "timestamp": r[8],
        }
        for r in rows
     ]