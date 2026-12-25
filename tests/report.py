"""Runs a test and leaves its last lines on GitHub's page of the run, where everybody can read them.
usage: python tests/report.py tests/netcheck.py [arguments]"""
import collections, os, platform, subprocess, sys, time

t0, last = time.monotonic(), collections.deque(maxlen=60)
p = subprocess.Popen([sys.executable, "-u", "-X", "faulthandler", *sys.argv[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
for line in p.stdout:
    line = line.decode(errors="replace").rstrip()
    print(line.encode(sys.stdout.encoding or "ascii", "replace").decode(sys.stdout.encoding or "ascii"), flush=True)
    last.append(line.split("\r")[-1][:300])
bad = p.wait()
if bad: last.append(f"exit code {bad} ({bad & 0xffffffff:#x})")
if os.environ.get("GITHUB_ACTIONS"):
    text = "\n".join(last if bad else list(last)[-25:])[-6000:].replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    where = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores, {time.monotonic() - t0:.0f}s"
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"::{'error' if bad else 'notice'} title={' '.join(sys.argv[1:])} on {where}::{text}")
sys.exit(bool(bad))
