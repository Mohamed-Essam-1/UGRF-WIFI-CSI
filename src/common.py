import numpy as np

# 64-subcarrier LLTF: indices 0-5, 32, 59-63 are null/guard -> drop them
VALID = list(range(6, 32)) + list(range(33, 59))   # 52 subcarriers
WIN = 100                                          # packets per window (~2 s at 50 Hz)


def parse_line(line):
    """'CSI,t,rssi,len,b0..b127' -> (rssi, amplitude[52]) or None"""
    p = line.strip().split(',')
    if len(p) != 132 or p[0] != 'CSI':
        return None
    try:
        rssi = int(p[2])
        raw = np.array(p[4:], dtype=np.int16)
    except ValueError:
        return None
    imag, real = raw[0::2], raw[1::2]
    amp = np.sqrt(real.astype(float) ** 2 + imag.astype(float) ** 2)
    return rssi, amp[VALID]


def features(amp_win, rssi_win, normalize=True):
    """v1. amp_win: (WIN, 52), rssi_win: (WIN,) -> 1D feature vector"""
    if normalize:
        # divide each packet by its own mean amplitude: removes gain / distance effects
        amp_win = amp_win / amp_win.mean(axis=1, keepdims=True)
    std_t = amp_win.std(axis=0)                             # variation over time per subcarrier
    diff_t = np.abs(np.diff(amp_win, axis=0)).mean(axis=0)  # packet-to-packet change
    return np.concatenate([std_t, diff_t,
                           [amp_win.std(), rssi_win.std(), np.ptp(rssi_win)]])


def features_v2(amp_win, rssi_win):
    """v2: noise-robust features (SVD / subcarrier correlation / spectrum).
    Thermal noise is independent across subcarriers, human motion is not,
    so these features depend much less on signal strength than a plain std."""
    a = amp_win / amp_win.mean(axis=1, keepdims=True)
    a = a - a.mean(axis=0)                                  # remove the static part
    U, S, Vt = np.linalg.svd(a, full_matrices=False)
    e = S ** 2
    total = e.sum() + 1e-12
    ratio = e[:3] / total                                   # energy concentrated in top 3 components
    with np.errstate(invalid="ignore", divide="ignore"):   # constant subcarrier -> NaN -> 0
        c = np.nan_to_num(np.corrcoef(a.T))
    adj_corr = np.abs(np.diag(c, 1)).mean()                 # correlation of neighbouring subcarriers
    comp = U[:, 0] * S[0]                                   # time series of the strongest component
    p = np.abs(np.fft.rfft(comp * np.hanning(len(comp)))) ** 2
    f = np.fft.rfftfreq(len(comp), d=0.02)                  # assumes ~50 packets/s
    ptot = p[1:].sum() + 1e-12
    bands = [(0.5, 2), (2, 5), (5, 10), (10, 25.1)]
    bp = [p[(f >= lo) & (f < hi)].sum() / ptot for lo, hi in bands]
    return np.array([*ratio, np.log10(total), adj_corr, *bp, a.std(), rssi_win.std()])


TRIM_SECONDS = 10   # first seconds of long recordings are dropped (person may still be leaving the room)


def load_recording(path, trim=True):
    """-> (rssi[N], amp[N, 52]); long (60 s) recordings lose their first TRIM_SECONDS."""
    d = np.load(path)
    if trim and len(d) > 1500:            # only long recordings (> ~30 s at 50 packets/s)
        d = d[TRIM_SECONDS * 50:]
    return d[:, 0], d[:, 1:]


def features_v3(amp_win, rssi_win):
    """v3 = v1 + v2 together (best leave-one-recording-out accuracy so far)."""
    return np.concatenate([features(amp_win, rssi_win), features_v2(amp_win, rssi_win)])


def parse_line_t(line):
    """Like parse_line but also returns the ESP32 timestamp: (t_ms, rssi, amp[52]) or None"""
    p = line.strip().split(',')
    if len(p) != 132 or p[0] != 'CSI':
        return None
    try:
        t = int(p[1])
        rssi = int(p[2])
        raw = np.array(p[4:], dtype=np.int16)
    except ValueError:
        return None
    imag, real = raw[0::2], raw[1::2]
    amp = np.sqrt(real.astype(float) ** 2 + imag.astype(float) ** 2)
    return t, rssi, amp[VALID]
