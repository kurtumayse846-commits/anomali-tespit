"""Kayıtlı modelle, yeniden eğitim yapmadan tahmin.
Örnek: python predict.py --Temperature 50 --Vibration 0.8 --Pressure 3.5 --Motor_RPM 1400 --Current 10 --Working_Hours 8
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf

BASE = Path(__file__).parent

def load():
    cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(BASE / "anomaly_model.keras")
    scaler = joblib.load(BASE / "scaler.joblib")
    return model, scaler, cfg

def validate(record, features):
    values = []
    for f in features:
        v = record.get(f)
        if v is None or str(v).strip() == "":
            raise ValueError(f"Eksik sensör bilgisi: {f}")
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{f} sayısal olmalı, girilen: {v!r}")
        if not np.isfinite(v):
            raise ValueError(f"{f} sonlu bir sayı olmalı")
        if v < 0:
            raise ValueError(f"{f} negatif olamaz: {v}")
        if f == "Working_Hours" and v > 24:
            raise ValueError("Working_Hours 24'ten büyük olamaz")
        values.append(v)
    if all(v == 0 for v in values):
        raise ValueError("Tüm sensörler sıfır: sensör/bağlantı arızası olabilir, ölçümü kontrol edin")
    return np.array([values])

def predict(record, model, scaler, cfg):
    # Yalnızca sensör alanları okunur; not/arşiv alanları yok sayılır.
    x = scaler.transform(validate(record, cfg["features"])).astype("float32")
    error = float(np.mean((x - model.predict(x, verbose=0)) ** 2))
    return {"error": error, "threshold": cfg["threshold"], "is_anomaly": int(error > cfg["threshold"])}

if __name__ == "__main__":
    model, scaler, cfg = load()
    p = argparse.ArgumentParser()
    for f in cfg["features"]:
        p.add_argument(f"--{f}")
    try:
        print(json.dumps(predict(vars(p.parse_args()), model, scaler, cfg), indent=2))
    except ValueError as e:
        raise SystemExit(f"HATA: {e}")
