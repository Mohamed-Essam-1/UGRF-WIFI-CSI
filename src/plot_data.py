# usage: py plot_data.py          (needs: py -m pip install matplotlib)
# Plots the "motion energy" of every recording over time (LOG scale, same axis for all)
# and prints how many packets look abnormal (mean amplitude far from the file's median).
import glob
import numpy as np
import matplotlib.pyplot as plt
from common import WIN, features

files = sorted(glob.glob("data_*.npy"))
results = []

for f in files:
    label = int(f.split('_')[1])
    d = np.load(f)
    rssi, amp = d[:, 0], d[:, 1:]
    t, e = [], []
    for s in range(0, len(d) - WIN, WIN // 4):
        feat = features(amp[s:s + WIN], rssi[s:s + WIN])
        t.append((s + WIN / 2) / 50.0)   # seconds (about 50 packets/s)
        e.append(feat[:52].mean())       # mean temporal std over subcarriers = motion energy
    m = amp.mean(axis=1)
    med = np.median(m)
    bad = np.mean((m > 2 * med) | (m < 0.5 * med))
    results.append((f, label, rssi.mean(), np.array(t), np.array(e)))
    print(f"{f:42s} label={label}  energy mean={np.mean(e):.4f} min={np.min(e):.4f} "
          f"max={np.max(e):.4f}  abnormal packets={bad * 100:.1f}%")

all_e = np.concatenate([r[4] for r in results])
fig, axes = plt.subplots(len(files), 1, figsize=(11, 1.7 * len(files)),
                         sharex=True, sharey=True, squeeze=False)
axes = axes[:, 0]

for ax, (f, label, rm, t, e) in zip(axes, results):
    ax.plot(t, e, color="tab:red" if label else "tab:blue")
    ax.set_yscale("log")
    ax.set_ylabel(f"{'human' if label else 'empty'}\n{rm:.0f} dBm", fontsize=8)

axes[0].set_ylim(all_e.min() * 0.8, all_e.max() * 1.25)
axes[-1].set_xlabel("time (s)")
fig.suptitle("Motion energy per recording (log scale, higher = more signal variation)")
plt.tight_layout()
plt.savefig("motion_energy.png", dpi=120)
plt.show()
