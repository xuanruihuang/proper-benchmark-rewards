"""Small job queue for the ICML additions (E1-E9) on the shared 5090 server.

Usage: 12_queue.py <jobs.txt> [max_parallel=4]
Each line of jobs.txt is one shell command run from ROOT with env/bin/python on PATH. A job starts only when
fewer than max_parallel are running, the machine has >= MIN_AVAIL_GB (env, default 150) available, and /data
has >= MIN_DISK_GB (env, default 5) free. Lines starting with 'HEAVY ' run alone (nothing else in parallel).
Finished jobs are appended to <jobs.txt>.done with their exit code, so a restarted queue skips them
(a job whose exit code was not 0 is retried once on restart). Logs: logs/q_<n>.log.
Threads: OMP/OPENBLAS/MKL = 4 per job; NUMPY_MADVISE_HUGEPAGE=0.
"""
import os, sys, time, shutil, subprocess
import psutil

ROOT = os.environ.get("OPD_ROOT", "/data/hxr/openproblems_denoise")
jobs_file = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MIN_AVAIL = float(os.environ.get("MIN_AVAIL_GB", 150))
MIN_DISK = float(os.environ.get("MIN_DISK_GB", 5))
ENV = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
           NUMEXPR_NUM_THREADS="4", NUMPY_MADVISE_HUGEPAGE="0",
           PATH=os.path.join(ROOT, "env", "bin") + os.pathsep + os.environ.get("PATH", ""))
done_file = jobs_file + ".done"
lines = [l.strip() for l in open(jobs_file) if l.strip() and not l.startswith("#")]
done = {}
if os.path.exists(done_file):
    for l in open(done_file):
        rc, cmd = l.rstrip("\n").split("\t", 1)
        done.setdefault(cmd, []).append(int(rc))
todo = [l for l in lines if not (0 in done.get(l, []) or len(done.get(l, [])) >= 2)]
print("queue: %d jobs, %d to run, max %d parallel" % (len(lines), len(todo), K), flush=True)
running = []  # (proc, cmd, heavy)


def ok_to_start():
    avail = psutil.virtual_memory().available / 2**30
    disk = shutil.disk_usage(ROOT).free / 2**30
    return avail >= MIN_AVAIL and disk >= MIN_DISK


while todo or running:
    for p, cmd, h in list(running):
        if p.poll() is not None:
            running.remove((p, cmd, h))
            open(done_file, "a").write("%d\t%s\n" % (p.returncode, cmd))
            print(time.strftime("%m-%d %H:%M"), "exit", p.returncode, cmd, flush=True)
    if todo:
        cmd = todo[0]
        heavy = cmd.startswith("HEAVY ")
        busy_heavy = any(h for _, _, h in running)
        can = (not busy_heavy) and ((heavy and not running) or (not heavy and len(running) < K))
        if can and ok_to_start():
            todo.pop(0)
            real = cmd[6:] if heavy else cmd
            n = sum(1 for _ in open(done_file)) if os.path.exists(done_file) else 0
            log = open(os.path.join(ROOT, "logs", "q_%s_%d_%d.log" % (os.path.basename(jobs_file), n, len(running))), "a")
            p = subprocess.Popen(real, shell=True, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
            running.append((p, cmd, heavy))
            print(time.strftime("%m-%d %H:%M"), "start", cmd, flush=True)
            continue
    time.sleep(20)
print("QUEUE DONE", flush=True)
