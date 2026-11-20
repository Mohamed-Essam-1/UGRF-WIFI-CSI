import glob, numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from common import WIN, features_v3, load_recording

X, y, groups = [], [], []
for gi, f in enumerate(sorted(glob.glob("data_*.npy"))):
    label = int(f.split('_')[1])
    rssi, amp = load_recording(f)
    for s in range(0, len(rssi) - WIN, WIN // 4):
        X.append(features_v3(amp[s:s + WIN], rssi[s:s + WIN]))
        y.append(label)
        groups.append(gi)          # windows from the same file stay together

X, y, groups = np.array(X), np.array(y), np.array(groups)
print("windows:", len(X), "| empty:", (y == 0).sum(), "| human:", (y == 1).sum())

clf = RandomForestClassifier(n_estimators=200, random_state=0)
k = min(4, len(set(groups)))
print("cross-val accuracy (split by recording):",
      cross_val_score(clf, X, y, groups=groups, cv=GroupKFold(k)).mean())

clf.fit(X, y)
joblib.dump(clf, "model.joblib")
print("saved model.joblib  (features: v3)")
