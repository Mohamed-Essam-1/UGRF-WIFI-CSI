# usage: py evaluate.py [v1|raw|v2|v3|v3c] [session]
#   v1  (default) = normalized features      raw = same features WITHOUT normalization
#   v2            = noise-robust features (SVD / correlation / spectrum)
#   v3            = v1 + v2 features together
#   v3c           = 5 summary numbers of v1 + v2 (fewer features, less overfitting)
#   session       = hold out a whole SESSION at a time (recordings more than 1 hour apart
#                   belong to different sessions) -> much stricter, closer to real use.
# Without "session": hold out one recording at a time.
# The first TRIM_SECONDS of long recordings are skipped (see common.py).
import re, sys, glob
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import confusion_matrix
from common import WIN, features, features_v2, load_recording


def compact_v1(a, r):
    an = a / a.mean(axis=1, keepdims=True)
    return np.array([an.std(axis=0).mean(), np.abs(np.diff(an, axis=0)).mean(),
                     an.std(), r.std(), np.ptp(r)])


mode = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "session" else "v1"
by_session = "session" in sys.argv[1:]
if mode == "raw":
    feat = lambda a, r: features(a, r, normalize=False)
elif mode == "v2":
    feat = features_v2
elif mode == "v3":
    feat = lambda a, r: np.concatenate([features(a, r), features_v2(a, r)])
elif mode == "v3c":
    feat = lambda a, r: np.concatenate([compact_v1(a, r), features_v2(a, r)])
else:
    feat = features
print("features:", mode, "| validation:",
      "leave-one-session-out" if by_session else "leave-one-recording-out")

files = sorted(glob.glob("data_*.npy"))

# session id per file: a gap of more than 1 hour between timestamps starts a new session
stamps = [int(re.findall(r"\d{10}", f)[0]) for f in files]
sess, sid, prev = {}, 0, None
for i in np.argsort(stamps):
    if prev is not None and stamps[i] - prev > 3600:
        sid += 1
    sess[i] = sid
    prev = stamps[i]

X, y, rec, grp = [], [], [], []
mean_rssi = {}
for gi, f in enumerate(files):
    label = int(f.split('_')[1])
    rssi, amp = load_recording(f)
    mean_rssi[gi] = rssi.mean()
    for s in range(0, len(rssi) - WIN, WIN // 4):
        X.append(feat(amp[s:s + WIN], rssi[s:s + WIN]))
        y.append(label)
        rec.append(gi)
        grp.append(sess[gi] if by_session else gi)

X, y, rec, grp = np.array(X), np.array(y), np.array(rec), np.array(grp)

clf = RandomForestClassifier(n_estimators=200, random_state=0)
pred = cross_val_predict(clf, X, y, groups=grp, cv=LeaveOneGroupOut())

print(f"\noverall accuracy: {(pred == y).mean():.3f}")
print("\nconfusion matrix  (rows = true 0/1, cols = predicted 0/1):")
print(confusion_matrix(y, pred))

print("\nper recording:")
print(f"{'file':42s} {'label':>5s} {'session':>7s} {'windows':>8s} {'acc':>6s} {'mean RSSI':>10s}")
for gi, f in enumerate(files):
    m = rec == gi
    acc = (pred[m] == y[m]).mean()
    print(f"{f:42s} {y[m][0]:5d} {sess[gi]:7d} {m.sum():8d} {acc:6.2f} {mean_rssi[gi]:10.1f}")

if by_session:
    print("\nper session (each one held out while the model trains on the others):")
    for s_id in sorted(set(sess.values())):
        m = np.array([sess[r] == s_id for r in rec])
        n0, n1 = (y[m] == 0).sum(), (y[m] == 1).sum()
        spec = (pred[m & (y == 0)] == 0).mean() if n0 else float("nan")
        sens = (pred[m & (y == 1)] == 1).mean() if n1 else float("nan")
        print(f"session {s_id}: windows={m.sum():4d}  empty={n0:4d}  human={n1:4d}  "
              f"empty-correct={spec:.2f}  human-correct={sens:.2f}")
