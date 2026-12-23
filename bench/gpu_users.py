"""Who is using the GPU right now: percent of the last N seconds per process. gpu_users.py [seconds]"""
import re, subprocess, sys, time
def read():
    out, pending = {}, 0
    for line in subprocess.run(["ioreg", "-l", "-w0", "-r", "-c", "AGXDeviceUserClient"], capture_output=True, text=True, errors="replace").stdout.splitlines():
        if m := re.search(r'"accumulatedGPUTime"=(\d+)', line): t = sum(map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', line)))
        else: t = None
        if m := re.search(r'"IOUserClientCreator" = "(.*)"', line): who = m[1]; out[who] = out.get(who, 0) + pending
        if t is not None: pending = t
        elif "+-o" in line: pending = 0
    return out
secs = float(sys.argv[1]) if len(sys.argv) > 1 else 3
a = read(); time.sleep(secs); b = read()
for k, v in sorted(((k, b[k] - a.get(k, 0)) for k in b), key=lambda x: -x[1])[:6]: print(f"{v / secs / 1e7:5.1f}%  {k}")
