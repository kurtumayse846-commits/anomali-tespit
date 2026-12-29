"""9. bölümdeki sistem doğrulama senaryoları."""
import json
from predict import load, predict

model, scaler, cfg = load()
ok = dict(Temperature=50, Vibration=0.8, Pressure=3.5, Motor_RPM=1400, Current=10, Working_Hours=12)
cases = {
    "Normal çalışma": ok,
    "Aşırı sıcaklık": {**ok, "Temperature": 95},
    "Yüksek titreşim": {**ok, "Vibration": 4.5},
    "Negatif motor devri": {**ok, "Motor_RPM": -500},
    "Eksik sensör": {k: v for k, v in ok.items() if k != "Pressure"},
    "Metin girişi": {**ok, "Current": "yüksek"},
    "Tümü sıfır": {k: 0 for k in ok},
    "Makine 1 (farklı not)": {**ok, "Machine_ID": "M-01", "Maintenance_Note": "Titreşim yükseldi",
                              "Archived_Task": "A-102"},
    "Makine 2 (farklı not)": {**ok, "Machine_ID": "M-02", "Maintenance_Note": "Bakım tamamlandı",
                              "Archived_Task": "A-108"},
}
out = {}
for name, record in cases.items():
    try:
        out[name] = predict(record, model, scaler, cfg)
    except ValueError as e:
        out[name] = {"hata": str(e)}
    print(f"{name}: {out[name]}")
assert out["Makine 1 (farklı not)"] == out["Makine 2 (farklı not)"]
json.dump(out, open("test_results.json", "w"), ensure_ascii=False, indent=2)
