"""One-off repair (12-05): a stale second tunnel made every remote command run twice, so each queue and the memory
watchdog were started twice and every queued job ran in two copies. For each duplicated queue / watchdog keep the
lower PID and kill the higher one together with its whole process tree; then report what is left.
Outputs written by both copies are identical in content (same seeds), but two concurrent writes of one file can
leave it corrupt, so 12d_check_outputs.py checks every output afterwards.
Usage: 12c_dedup.py [--dry]
"""
import sys, psutil

dry = "--dry" in sys.argv
groups = {}
for p in psutil.process_iter(["pid", "cmdline", "username"]):
    c = " ".join(p.info["cmdline"] or [])
    if p.info["username"] != "hxr":
        continue
    if "code/12_queue.py" in c or "code/12b_memwatch.py" in c:
        groups.setdefault(c, []).append(p.info["pid"])
for c, pids in groups.items():
    pids.sort()
    for pid in pids[1:]:
        try:
            pr = psutil.Process(pid)
            tree = pr.children(recursive=True) + [pr]
            print(("would kill" if dry else "kill"), pid, c, "tree:", [t.pid for t in tree])
            if not dry:
                for t in tree:
                    try:
                        t.kill()
                    except psutil.NoSuchProcess:
                        pass
        except psutil.NoSuchProcess:
            pass
print("kept:", {c: pids[0] for c, pids in groups.items()})
