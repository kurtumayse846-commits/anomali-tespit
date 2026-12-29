"""Ön işleme, 3 kayıp fonksiyonu deneyi, değerlendirme, kaydetme ve yeniden yükleme."""
import json, math, time
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
from predict import load, predict

SEED, EPOCHS, BATCH, DELTA = 42, 20, 32, 1.0
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]

df = pd.read_csv("factory_dataset.csv")
norm = df[df.Is_Anomaly == 0].sample(frac=1, random_state=SEED)
anom = df[df.Is_Anomaly == 1]
train, val, test_n = norm[:1050], norm[1050:1200], norm[1200:]
test = pd.concat([test_n, anom])
scaler = StandardScaler().fit(train[FEATURES].values)
X_tr, X_va, X_te = (scaler.transform(d[FEATURES].values).astype("float32") for d in (train, val, test))
y = test.Is_Anomaly.values
print("Eğitim girdi/hedef:", X_tr.shape, X_tr.shape, "| Doğrulama:", X_va.shape, "| Test:", X_te.shape)

def build():
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input((6,)),
        L.Dense(64, activation="relu"), L.Dense(32, activation="relu"), L.Dense(16, activation="relu"),
        L.Dense(3, activation="linear", name="bottleneck"),
        L.Dense(16, activation="relu"), L.Dense(32, activation="relu"), L.Dense(64, activation="relu"),
        L.Dense(6, activation="linear", name="cikis")])

base = build()
base.summary()
assert base.count_params() == 6217
init = base.get_weights()

def errors(model, X):
    """Tüm modeller için ortak yeniden oluşturma hatası: kayıt başına MSE."""
    return np.mean((X - model.predict(X, verbose=0)) ** 2, axis=1)

rows, models, curves = [], {}, {}
for name, loss in [("A_MSE", "mse"), ("B_MAE", "mae"), ("C_Huber", tf.keras.losses.Huber(delta=DELTA))]:
    tf.keras.utils.set_random_seed(SEED)          # aynı batch sırası
    m = build(); m.set_weights(init)              # aynı başlangıç ağırlıkları
    m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss=loss)
    t = time.perf_counter()
    h = m.fit(X_tr, X_tr, validation_data=(X_va, X_va), epochs=EPOCHS, batch_size=BATCH, verbose=0)
    duration = time.perf_counter() - t
    thr = float(np.percentile(errors(m, X_va), 95))
    pred = (errors(m, X_te) > thr).astype(int)
    diff = X_te - m.predict(X_te, verbose=0)
    rows.append({"model": name,
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred),
        "test_mse": float(np.mean(diff ** 2)), "test_mae": float(np.mean(np.abs(diff))),
        "test_normal_mse": float(np.mean(diff[y == 0] ** 2)),
        "test_normal_mae": float(np.mean(np.abs(diff[y == 0]))),
        "val_recon_mse": float(errors(m, X_va).mean()), "threshold": thr,
        "train_seconds": duration, "final_train_loss": h.history["loss"][-1],
        "final_val_loss": h.history["val_loss"][-1], "iterations": math.ceil(len(X_tr) / BATCH) * EPOCHS})
    models[name], curves[name] = m, h.history
    ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=["Normal", "Anomali"]).plot()
    plt.title(name); plt.savefig(f"cm_{name}.png", dpi=120); plt.close()
    plt.hist([errors(m, X_te)[y == 0], errors(m, X_te)[y == 1]],
             bins=np.logspace(-4, 3, 50), label=["Normal", "Anomali"])
    plt.axvline(thr, color="k", ls="--", label="eşik"); plt.xscale("log"); plt.legend()
    plt.title(f"{name} yeniden oluşturma hatası"); plt.savefig(f"errors_{name}.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, (name, h) in zip(ax, curves.items()):
    a.plot(h["loss"], label="eğitim"); a.plot(h["val_loss"], label="doğrulama"); a.set_title(name); a.legend()
plt.tight_layout(); plt.savefig("loss_curves.png", dpi=120); plt.close()

res = pd.DataFrame(rows); res.to_csv("results.csv", index=False)
print(res.T.to_string())

best = res.loc[res.val_recon_mse.idxmin()]
model = models[best.model]
model.save("anomaly_model.keras")
joblib.dump(scaler, "scaler.joblib")
json.dump({"best_model": best.model, "threshold": best.threshold, "features": FEATURES,
           "huber_delta": DELTA, "error_metric": "mse"}, open("config.json", "w"), indent=2)
before = model.predict(X_te, verbose=0)
m2, sc2, cfg = load()
after = m2.predict(sc2.transform(test[FEATURES].values).astype("float32"), verbose=0)
assert np.allclose(before, after, atol=1e-6)
assert np.array_equal(errors(model, X_te) > best.threshold, np.mean((X_te-after)**2, axis=1) > cfg["threshold"])
print("En iyi:", best.model, "| Yeniden yükleme doğrulandı, maks fark:", np.abs(before - after).max())
