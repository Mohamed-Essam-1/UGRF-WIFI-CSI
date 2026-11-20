# usage: py collect.py PORT LABEL SECONDS [TAG] [DELAY]
#   py collect.py COM6 0 60 2m 15   -> 15 s countdown (leave the room), then record 60 s, label 0 = empty
#   py collect.py COM6 1 60 2m 5    -> label 1 = person present/moving
import sys, time, serial, numpy as np
from common import parse_line

port, label, secs = sys.argv[1], sys.argv[2], int(sys.argv[3])
tag = sys.argv[4] if len(sys.argv) > 4 else "x"
delay = int(sys.argv[5]) if len(sys.argv) > 5 else 0

ser = serial.Serial(port, 921600, timeout=1)
for i in range(delay, 0, -1):
    print(f"recording starts in {i:2d} s ...", end="\r", flush=True)
    time.sleep(1)
ser.reset_input_buffer()               # drop everything received during the countdown
print("\a" + "collecting...                    ")

rows, t0 = [], time.time()
while time.time() - t0 < secs:
    r = parse_line(ser.readline().decode(errors='ignore'))
    if r:
        rows.append(np.concatenate([[r[0]], r[1]]))   # [rssi, amp...]
arr = np.array(rows)
name = f"data_{label}_{int(t0)}_{tag}.npy"
np.save(name, arr)
print("\a" + f"saved {len(arr)} packets -> {name}")
