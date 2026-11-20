# usage: py live.py COM6
# Reads CSI from the RX, predicts every 25 packets (~0.5 s) on a 100-packet window (~2 s)
# and smooths the output with a majority vote over the last 5 predictions.
import sys, serial, joblib, numpy as np
from collections import deque
from common import WIN, parse_line, features_v3

clf = joblib.load("model.joblib")
ser = serial.Serial(sys.argv[1], 921600, timeout=1)
ser.reset_input_buffer()
amp_buf, rssi_buf, count = deque(maxlen=WIN), deque(maxlen=WIN), 0
hist = deque(maxlen=5)          # majority vote over last 5 predictions

print("running... (Ctrl+C to stop)")
while True:
    r = parse_line(ser.readline().decode(errors='ignore'))
    if not r:
        continue
    rssi_buf.append(r[0]); amp_buf.append(r[1]); count += 1
    if len(amp_buf) == WIN and count % 25 == 0:
        f = features_v3(np.array(amp_buf), np.array(rssi_buf)).reshape(1, -1)
        p = clf.predict_proba(f)[0, 1]
        hist.append(p > 0.5)
        state = "HUMAN" if sum(hist) > len(hist) / 2 else "EMPTY"
        print(f"{state:6s} (p_human={p:.2f}, rssi={np.mean(rssi_buf):.0f} dBm)")
