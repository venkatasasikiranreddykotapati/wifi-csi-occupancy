"""
LIVE OCCUPANCY ESTIMATION - final 3-room model.
10 s sliding window (matches training), prediction every 2 s,
majority-vote smoothing over the last 5 predictions.
"""
import serial, time, joblib
import numpy as np
from collections import deque

PORT = "/dev/ttyUSB0"
BAUD = 921600
FS = 30
WIN = 300            # 10 s window - MUST match training
PREDICT_EVERY = 2.0
SMOOTH_N = 5

bundle = joblib.load("model.pkl")
model = bundle["model"]
feature_names = bundle["features"]
print(f"Model: {type(model).__name__}, {len(feature_names)} features, classes {model.classes_}")

def window_features(W):
    f = {}
    std_t = W.std(axis=0)
    f["std_mean"] = std_t.mean()
    f["std_max"] = std_t.max()
    f["std_p90"] = np.percentile(std_t, 90)
    f["std_spread"] = std_t.std()
    d = np.abs(np.diff(W, axis=0))
    f["motion_mean"] = d.mean()
    f["motion_max"] = d.mean(axis=1).max()
    f["motion_std"] = d.mean(axis=1).std()
    ms = W.mean(axis=0)
    f["spec_std"] = ms.std()
    f["spec_range"] = ms.max() - ms.min()
    nb = max(1, W.shape[1] // 4)
    for b in range(4):
        f[f"band{b}_std"] = W[:, b*nb:(b+1)*nb].std(axis=0).mean()
    sub = W[:, ::8]
    C = np.corrcoef(sub.T)
    iu = np.triu_indices_from(C, k=1)
    f["corr_mean"] = np.nanmean(C[iu])
    f["corr_std"] = np.nanstd(C[iu])
    ts = W.mean(axis=1); ts = ts - ts.mean()
    fft = np.abs(np.fft.rfft(ts))**2
    fr = np.fft.rfftfreq(len(ts), d=1/FS)
    tot = fft.sum() + 1e-12
    f["band_0_1Hz"] = fft[(fr > 0.1) & (fr <= 1)].sum()/tot
    f["band_1_3Hz"] = fft[(fr > 1) & (fr <= 3)].sum()/tot
    f["band_3_8Hz"] = fft[(fr > 3) & (fr <= 8)].sum()/tot
    p = fft/tot
    f["spec_entropy"] = -(p*np.log2(p+1e-12)).sum()
    f["peak_freq"] = fr[np.argmax(fft[1:]) + 1] if len(fft) > 1 else 0.0
    return f

ser = serial.Serial(PORT, BAUD, timeout=1)
buf = deque(maxlen=WIN)
hist = deque(maxlen=SMOOTH_N)
last = time.time()
print("Filling 10 s window... first prediction in ~10 seconds\n")
print("  COUNT   STATE       raw  conf   probabilities [0 1 2 3]")
print("  " + "-"*58)

try:
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if "CSI_DATA" not in line:
            continue
        try:
            s = line.rindex('[') + 1
            e = line.rindex(']')
            v = [int(x) for x in line[s:e].split(",")]
            if len(v) != 384:
                continue
            iq = np.array(v, dtype=float).reshape(-1, 2)
            buf.append(np.sqrt(iq[:, 0]**2 + iq[:, 1]**2))
        except (ValueError, IndexError):
            continue

        if len(buf) == WIN and (time.time() - last) >= PREDICT_EVERY:
            last = time.time()
            A = np.array(buf)
            act = A.mean(axis=0) > 1.0
            A = A[:, act]
            A = A / (A.mean(axis=1, keepdims=True) + 1e-12)
            f = window_features(A)
            x = np.array([[f[n] for n in feature_names]])
            raw = model.predict(x)[0]
            prob = model.predict_proba(x)[0]
            hist.append(raw)
            smooth = max(set(hist), key=list(hist).count)
            state = "OCCUPIED" if smooth > 0 else "EMPTY   "
            pstr = " ".join(f"{p:.2f}" for p in prob)
            print(f"    {smooth}     {state}      {raw}   {prob.max()*100:3.0f}%   {pstr}")
except KeyboardInterrupt:
    ser.close()
    print("\nStopped.")
