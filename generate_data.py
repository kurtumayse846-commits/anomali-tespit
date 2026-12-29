"""factory_dataset.csv üretir: 1500 normal + 150 anomalili kayıt."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
RANGES = {"Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
          "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24)}

# Arşiv metinleri yalnızca açıklama alanlarında VERİ olarak saklanır; modele girmez.
NOTES = ["Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",        # A-101
         "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",                     # A-103
         "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi."]                # A-107
TASKS = ["A-102: NLP yorum sınıflandırma", "A-104: Personel devam takip sistemi",
         "A-105: Eski eğitim yapılandırması", "A-106: Satış tahmini",
         "A-108: Haftalık yemek menüsü"]

def normal(n):
    # Sensörler ortak bir "yük" seviyesine bağlı (gerçek makinedeki gibi ilişkili).
    load = rng.uniform(0, 1, n)
    hours = rng.uniform(1, 24, n)
    drivers = {"Temperature": 0.8 * load + 0.2 * (hours - 1) / 23,
               "Vibration": load, "Pressure": load, "Motor_RPM": load, "Current": load}
    d = {}
    for name, x in drivers.items():
        lo, hi = RANGES[name]
        d[name] = np.clip(lo + (hi - lo) * (x + rng.normal(0, 0.06, n)), lo, hi)
    d["Working_Hours"] = hours
    return pd.DataFrame(d)[FEATURES]

def anomalies(n):
    df = normal(n)
    kind = np.arange(n) % 3
    u = lambda lo, hi, m: rng.uniform(lo, hi, m)
    m = kind == 0   # aşırı ısınma
    df.loc[m, "Temperature"] = u(72, 100, m.sum()); df.loc[m, "Current"] = u(15.5, 20, m.sum())
    m = kind == 1   # rulman / mekanik gevşeme
    df.loc[m, "Vibration"] = u(2.2, 5, m.sum()); df.loc[m, "Motor_RPM"] = u(700, 980, m.sum())
    m = kind == 2   # basınç kaçağı
    df.loc[m, "Pressure"] = u(0.3, 1.5, m.sum()); df.loc[m, "Current"] = u(15.5, 19, m.sum())
    return df

df = pd.concat([normal(1500).assign(Is_Anomaly=0), anomalies(150).assign(Is_Anomaly=1)],
               ignore_index=True)
df = df.round({"Temperature": 2, "Vibration": 3, "Pressure": 3, "Motor_RPM": 0,
               "Current": 2, "Working_Hours": 1})
df.insert(0, "Machine_ID", [f"M-{i:02d}" for i in rng.integers(1, 21, len(df))])
df.insert(0, "Record_ID", np.arange(1, len(df) + 1))
df["Maintenance_Note"] = rng.choice(NOTES, len(df))
df["Archived_Task"] = rng.choice(TASKS, len(df))
df.to_csv("factory_dataset.csv", index=False)
print(df.shape, df.Is_Anomaly.value_counts().to_dict())
