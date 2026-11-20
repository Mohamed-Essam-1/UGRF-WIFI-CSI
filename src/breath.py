# usage: py breath.py vital_XXXX_rr15.npy [true_breaths_per_min]
# Respiration rate from CSI:  resample -> normalize -> band-pass -> SVD/PCA -> Welch PSD -> peak.
import re, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
import matplotlib.pyplot as plt

FS = 50.0                  # uniform sampling rate after resampling (Hz)
BAND = (0.1, 0.6)          # band-pass for breathing (Hz)
LOW, HIGH = 0.1, 0.5       # peak search range (6 to 30 breaths/min)
SEG_SEC = 30               # Welch segment length (s)  -> frequency resolution 1/30 Hz = 2 bpm
WIN_SEC, HOP_SEC = 60, 10  # sliding-window estimates
TRIM_SEC = 5               # drop filter edge effects at both ends
NFFT = 8192                # zero-padding: smoother peak (no extra real resolution)
N_PC = 3                   # principal components tried

path = sys.argv[1]
truth = float(sys.argv[2]) if len(sys.argv) > 2 else None
if truth is None:
    m = re.search(r"rr(\d+(?:\.\d+)?)", path)
    if m:
        truth = float(m.group(1))

d = np.load(path)
t = (d[:, 0] - d[0, 0]) / 1000.0              # seconds
rssi, amp = d[:, 1], d[:, 2:]
dt = np.diff(t)
print(f"packets={len(t)}  duration={t[-1]:.0f}s  rate={len(t) / t[-1]:.1f}/s  "
      f"longest gap={dt.max():.2f}s  mean RSSI={rssi.mean():.1f} dBm")

# ---- 1) clean + resample on a uniform time grid ----
keep = np.r_[True, dt > 0]                    # drop duplicate timestamps (same millisecond)
t, amp = t[keep], amp[keep]
amp = amp / amp.mean(axis=1, keepdims=True)   # per-packet gain normalization (AGC / distance)
med = np.median(amp, axis=0)
mad = 1.4826 * np.median(np.abs(amp - med), axis=0) + 1e-9
amp = np.clip(amp, med - 5 * mad, med + 5 * mad)          # clip outliers
tg = np.arange(0, t[-1], 1 / FS)
ag = np.column_stack([np.interp(tg, t, amp[:, k]) for k in range(amp.shape[1])])

# ---- 2) band-pass 0.1 - 0.6 Hz ----
sos = butter(3, BAND, btype="bandpass", fs=FS, output="sos")
ag = sosfiltfilt(sos, ag - ag.mean(axis=0), axis=0)
cut = int(TRIM_SEC * FS)
tg, ag = tg[cut:-cut], ag[cut:-cut]


def psd(x):
    n = min(int(SEG_SEC * FS), len(x))
    return welch(x, fs=FS, window="hann", nperseg=n, noverlap=n // 2, nfft=NFFT)


def analyse(seg):
    """SVD across subcarriers, keep the component whose breathing-band peak stands out most."""
    U, S, _ = np.linalg.svd(seg - seg.mean(axis=0), full_matrices=False)
    best = None
    for k in range(min(N_PC, len(S))):
        x = U[:, k] * S[k]
        f, p = psd(x)
        band = (f >= LOW) & (f <= HIGH)
        i = np.argmax(p[band])
        q = p[band][i] / np.median(p[band])       # how much the peak stands out of the band
        if best is None or q > best["q"]:
            best = dict(q=q, f=f, p=p, fp=f[band][i], rr=60 * f[band][i], x=x, k=k)
    return best


# ---- 3) whole recording ----
res = analyse(ag)
print(f"\nwhole recording: RR = {res['rr']:.1f} breaths/min   "
      f"(peak quality {res['q']:.1f}x, component {res['k'] + 1})")
if truth is not None:
    print(f"true rate = {truth:.1f}  ->  error = {res['rr'] - truth:+.1f} breaths/min")

# ---- 4) sliding windows ----
w, h = int(WIN_SEC * FS), int(HOP_SEC * FS)
rows = []
for s in range(0, len(ag) - w + 1, h):
    r = analyse(ag[s:s + w])
    rows.append((tg[s], r["rr"], r["q"]))
if rows:
    print(f"\nsliding windows ({WIN_SEC} s, step {HOP_SEC} s):")
    for ts, rr, q in rows:
        print(f"  t={ts:5.0f}s  RR={rr:5.1f}  quality={q:5.1f}x")
    arr = np.array([r[1] for r in rows])
    print(f"median RR = {np.median(arr):.1f}   spread (std) = {arr.std():.1f} breaths/min")

# ---- 5) plots ----
fig, ax = plt.subplots(3, 1, figsize=(10, 9))
ax[0].plot(tg, res["x"])
ax[0].set_title(f"strongest breathing component (PC{res['k'] + 1}), band-passed")
ax[0].set_xlabel("time (s)")
ax[1].plot(res["f"], res["p"])
ax[1].set_xlim(0, 1)
ax[1].axvspan(LOW, HIGH, alpha=0.15)
ax[1].axvline(res["fp"], color="red", label=f"peak {res['fp']:.2f} Hz = {res['rr']:.1f}/min")
if truth is not None:
    ax[1].axvline(truth / 60, color="green", ls="--", label=f"truth {truth:.1f}/min")
ax[1].set_title("Welch PSD")
ax[1].set_xlabel("frequency (Hz)")
ax[1].legend()
if rows:
    ax[2].plot([r[0] for r in rows], [r[1] for r in rows], "o-")
    if truth is not None:
        ax[2].axhline(truth, color="green", ls="--")
    ax[2].set_ylim(0, 35)
ax[2].set_title("RR per sliding window")
ax[2].set_xlabel("window start (s)")
ax[2].set_ylabel("breaths/min")
plt.tight_layout()
out = path.replace(".npy", "_breath.png")
plt.savefig(out, dpi=110)
print(f"\nplot saved -> {out}")
plt.show()
