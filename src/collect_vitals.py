# usage: py collect_vitals.py PORT SECONDS [TAG] [DELAY]
#   py collect_vitals.py COM6 120 rr15 10
#       -> 10 s countdown (sit down, relax), then record 120 s.
#   TAG "rr15" = your true breathing rate was 15 breaths/min (paced, or counted by you).
#   TAG "empty" = nobody in the room (negative control).
# Saves vital_<time>_<tag>.npy with columns [t_ms, rssi, 52 amplitudes].
import sys, time, serial, numpy as np
from common import parse_line_t

port, secs = sys.argv[1], int(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else "x"
delay = int(sys.argv[4]) if len(sys.argv) > 4 else 0

ser = serial.Serial(port, 921600, timeout=1)
for i in range(delay, 0, -1):
    print(f"recording starts in {i:2d} s ...", end="\r", flush=True)
    time.sleep(1)
ser.reset_input_buffer()
print("\a" + "recording... stay still and breathe normally          ")

rows, t0, last = [], time.time(), 0
while time.time() - t0 < secs:
    r = parse_line_t(ser.readline().decode(errors='ignore'))
    if r:
        rows.append(np.concatenate([[r[0], r[1]], r[2]]))
    el = int(time.time() - t0)
    if el != last and el % 30 == 0:
        last = el
        print(f"  {el}/{secs} s", flush=True)

arr = np.array(rows)
name = f"vital_{int(t0)}_{tag}.npy"
np.save(name, arr)
print("\a" + f"saved {len(arr)} packets ({len(arr) / secs:.1f}/s) -> {name}")
