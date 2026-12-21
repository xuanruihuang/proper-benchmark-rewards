"""Memory watchdog for this study's jobs on the shared 5090 server (rule: the machine keeps >= 100 GB available).

Every 15 s: if available memory < LOW_GB (env, default 100), kill the largest running job of this study (a process
whose command line contains 'code/0' 'code/1' of /data/hxr/openproblems_denoise and runs env/bin/python), log it,
and wait 60 s before acting again. Killed jobs are recorded by the queue with a non-zero exit and retried once when
the queue is restarted. Runs until the file logs/memwatch.stop exists.
Usage: 12b_memwatch.py
"""
import os, time, psutil

ROOT = "/data/hxr/openproblems_denoise"
LOW = float(os.environ.get("LOW_GB", 100))
log = open(os.path.join(ROOT, "logs", "memwatch.log"), "a")
me = os.getpid()


def ours():
    out = []
    for p in psutil.process_iter(["pid", "cmdline", "memory_info", "username"]):
        try:
            c = " ".join(p.info["cmdline"] or [])
            if p.info["pid"] != me and "python" in c and ("code/0" in c or "code/1" in c) and \
                    "12_queue" not in c and "12b_memwatch" not in c and p.info["username"] == "hxr" and \
                    p.cwd().startswith(ROOT):
                out.append((p.info["memory_info"].rss, p.info["pid"], c))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return sorted(out, reverse=True)


while not os.path.exists(os.path.join(ROOT, "logs", "memwatch.stop")):
    avail = psutil.virtual_memory().available / 2**30
    if avail < LOW:
        jobs = ours()
        if jobs:
            rss, pid, c = jobs[0]
            try:
                psutil.Process(pid).kill()
                log.write("%s avail %.0f GB < %.0f: killed pid %d (%.1f GB) %s\n" % (
                    time.strftime("%m-%d %H:%M:%S"), avail, LOW, pid, rss / 2**30, c[:200]))
            except psutil.NoSuchProcess:
                pass
        else:
            log.write("%s avail %.0f GB < %.0f: none of our jobs running\n" % (time.strftime("%m-%d %H:%M:%S"), avail, LOW))
        log.flush()
        time.sleep(60)
    time.sleep(15)
