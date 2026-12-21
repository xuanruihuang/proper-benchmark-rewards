"""Memory watchdog for the L5 rerun (complement truth; 14_downsample_truth.py run from code_l5/).

Same rule as 12b_memwatch.py (the machine keeps >= LOW_GB available, default 100): every 15 s, if available memory
is below LOW_GB, kill the largest running process whose command line contains 'code_l5/14_downsample_truth.py'
(and its children), log it, wait 60 s. The queue records the kill as a non-zero exit; rerunning the same command
resumes (methods already written are skipped). Runs until logs/l5_memwatch.stop exists.
Usage: 14c_l5_memwatch.py
"""
import os, time, psutil

ROOT = "/data/hxr/openproblems_denoise"
LOW = float(os.environ.get("LOW_GB", 100))
log = open(os.path.join(ROOT, "logs", "l5_memwatch.log"), "a")
me = os.getpid()


def ours():
    out = []
    for p in psutil.process_iter(["pid", "cmdline", "username"]):
        try:
            c = " ".join(p.info["cmdline"] or [])
            if p.info["pid"] != me and p.info["username"] == "hxr" and "python" in c and \
                    "code_l5/14_downsample_truth.py" in c and not c.startswith("/bin/sh"):
                rss = p.memory_info().rss + sum(ch.memory_info().rss for ch in p.children(recursive=True))
                out.append((rss, p.info["pid"], c))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return sorted(out, reverse=True)


while not os.path.exists(os.path.join(ROOT, "logs", "l5_memwatch.stop")):
    avail = psutil.virtual_memory().available / 2**30
    if avail < LOW:
        J = ours()
        if J:
            rss, pid, c = J[0]
            try:
                p = psutil.Process(pid)
                for ch in p.children(recursive=True):
                    ch.kill()
                p.kill()
                log.write("%s avail %.0f GB: killed %d (%.1f GB) %s\n" % (time.strftime("%m-%d %H:%M:%S"), avail,
                                                                            pid, rss / 2**30, c)); log.flush()
            except psutil.NoSuchProcess:
                pass
            time.sleep(60)
            continue
    time.sleep(15)
