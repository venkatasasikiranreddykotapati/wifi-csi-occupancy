"""
Embedded performance characterization on Raspberry Pi 5.
Measures feature-extraction and inference latency, CPU load, memory footprint,
and the real-time margin for different configurations.
"""
import time, glob, resource
import numpy as np
import joblib, psutil

FS = 30

def parse_file(path, limit=4000):
    amps = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if "CSI_DATA" not in line:
                continue
            try:
                s = line.rindex('[') + 1
                e = line.rindex(']')
                v = [int(x) for x in line[s:e].split(",")]
                if len(v) != 384:
                    continue
                iq = np.array(v, dtype=float).reshape(-1, 2)
                amps.append(np.sqrt(iq[:, 0]**2 + iq[:, 1]**2))
                if len(amps) >= limit:
                    break
            except (ValueError, IndexError):
                continue
    return np.array(amps)

def window_features(W):
    f = {}
    std_t = W.std(axis=0)
    f["std_mean"] = std_t.mean(); f["std_max"] = std_t.max()
    f["std_p90"] = np.percentile(std_t, 90); f["std_spread"] = std_t.std()
    d = np.abs(np.diff(W, axis=0))
    f["motion_mean"] = d.mean(); f["motion_max"] = d.mean(axis=1).max()
    f["motion_std"] = d.mean(axis=1).std()
    ms = W.mean(axis=0)
    f["spec_std"] = ms.std(); f["spec_range"] = ms.max() - ms.min()
    nb = max(1, W.shape[1] // 4)
    for b in range(4):
        f[f"band{b}_std"] = W[:, b*nb:(b+1)*nb].std(axis=0).mean()
    sub = W[:, ::8] if W.shape[1] >= 16 else W
    C = np.corrcoef(sub.T); iu = np.triu_indices_from(C, k=1)
    f["corr_mean"] = np.nanmean(C[iu]); f["corr_std"] = np.nanstd(C[iu])
    ts = W.mean(axis=1); ts = ts - ts.mean()
    fft = np.abs(np.fft.rfft(ts))**2
    fr = np.fft.rfftfreq(len(ts), d=1/FS); tot = fft.sum() + 1e-12
    f["band_0_1Hz"] = fft[(fr > 0.1) & (fr <= 1)].sum()/tot
    f["band_1_3Hz"] = fft[(fr > 1) & (fr <= 3)].sum()/tot
    f["band_3_8Hz"] = fft[(fr > 3) & (fr <= 8)].sum()/tot
    p = fft/tot; f["spec_entropy"] = -(p*np.log2(p+1e-12)).sum()
    f["peak_freq"] = fr[np.argmax(fft[1:]) + 1] if len(fft) > 1 else 0.0
    return f

# ---------- load model and data ----------
bundle = joblib.load("model.pkl")
model, names = bundle["model"], bundle["features"]
files = sorted(glob.glob("data/*.csv"))
A_full = parse_file(files[0])
print(f"Platform: Raspberry Pi 5, {psutil.cpu_count()} cores")
print(f"Test data: {A_full.shape[0]} packets x {A_full.shape[1]} raw subcarriers")
print(f"Model: {type(model).__name__}, {len(names)} features\n")

def bench(win_pkts, n_sub, reps=30):
    A = A_full.copy()
    active = A.mean(axis=0) > 1.0
    A = A[:, active]
    if n_sub < A.shape[1]:
        idx = np.linspace(0, A.shape[1]-1, n_sub).astype(int)
        A = A[:, idx]
    A = A / (A.mean(axis=1, keepdims=True) + 1e-12)
    t_feat, t_pred = [], []
    for i in range(reps):
        s = (i * 17) % max(1, A.shape[0] - win_pkts)
        W = A[s:s+win_pkts]
        if W.shape[0] < win_pkts:
            continue
        t0 = time.perf_counter(); f = window_features(W); t1 = time.perf_counter()
        x = np.array([[f.get(n, 0.0) for n in names]])
        t2 = time.perf_counter(); model.predict(x); t3 = time.perf_counter()
        t_feat.append((t1-t0)*1000); t_pred.append((t3-t2)*1000)
    return np.mean(t_feat), np.std(t_feat), np.mean(t_pred), np.std(t_pred)

print(f"{'Configuration':32s} {'Features [ms]':>16s} {'Inference [ms]':>16s} {'Total [ms]':>12s}")
print("-"*80)
configs = [
    ("10 s window, 166 subcarriers", 300, 166),
    ("10 s window,  32 subcarriers", 300, 32),
    ("10 s window,  16 subcarriers", 300, 16),
    (" 5 s window, 166 subcarriers", 150, 166),
    (" 5 s window,  16 subcarriers", 150, 16),
]
results = []
for name, win, nsub in configs:
    fm, fs_, pm, ps = bench(win, nsub)
    results.append((name, fm, pm))
    print(f"{name:32s} {fm:9.2f} ± {fs_:4.2f} {pm:9.2f} ± {ps:4.2f} {fm+pm:11.2f}")

# ---------- real-time margin ----------
print("\nReal-time margin (prediction every 2 s):")
for name, fm, pm in results:
    total_s = (fm + pm) / 1000
    print(f"  {name:32s} {total_s*1000:6.1f} ms / 2000 ms  ->  duty cycle {total_s/2*100:5.2f}%")

# ---------- CPU and memory ----------
print("\nSustained-load test (10 s of continuous processing at 10 s/166 sc)...")
proc = psutil.Process()
proc.cpu_percent(interval=None)
t_end = time.time() + 10
n = 0
A = A_full[:, A_full.mean(axis=0) > 1.0]
A = A / (A.mean(axis=1, keepdims=True) + 1e-12)
while time.time() < t_end:
    W = A[(n*7) % max(1, A.shape[0]-300):][:300]
    if W.shape[0] < 300:
        n += 1; continue
    f = window_features(W)
    model.predict(np.array([[f.get(k, 0.0) for k in names]]))
    n += 1
cpu = proc.cpu_percent(interval=None)
mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"  Windows processed in 10 s : {n}")
print(f"  Throughput                : {n/10:.1f} windows/s")
print(f"  CPU utilisation (1 core)  : {cpu:.1f} %")
print(f"  Peak memory (RSS)         : {mem:.1f} MB")
print(f"\nHeadroom: system needs 0.5 windows/s -> {(n/10)/0.5:.0f}x real-time capability")
