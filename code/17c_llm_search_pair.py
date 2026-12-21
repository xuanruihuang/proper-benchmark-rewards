"""Addendum ten: run the R0 and the R2 search of one seed at the same time on one vLLM engine (12-17).

17_llm_search.py is used unchanged: it is loaded twice, each copy with its own arguments and its own random generator
(same seed and same draws as when run alone), and its main() runs in a thread. The engine is shared behind a lock, so
one search generates while the other one's candidates are being evaluated. Batches, prompts, parents and the sampling
seed of every candidate are those of the single runs; only the waiting time changes.
Usage: 17c_llm_search_pair.py <seed> <budget>      (environment as for 17_llm_search.py)
"""
import importlib.util, os, random, signal, subprocess, sys, threading, time, traceback, types

HERE = os.path.dirname(os.path.abspath(__file__))


def load(reward, seed, budget):
    sys.argv = ["17_llm_search.py", reward, str(seed), str(budget)]
    spec = importlib.util.spec_from_file_location("search_" + reward, os.path.join(HERE, "17_llm_search.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.random = random.Random()          # main() seeds it; the two searches must not share one generator
    return m


def stop_children():
    """End the engine process (a child of this one) and wait for it, so that the card is free when this script ends."""
    kids = [int(p) for p in subprocess.run(["ps", "-o", "pid=", "--ppid", str(os.getpid())], capture_output=True,
                                           text=True).stdout.split()]
    for sig, wait in ((signal.SIGTERM, 40), (signal.SIGKILL, 20)):
        for p in kids:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        for _ in range(wait):
            kids = [p for p in kids if os.path.exists("/proc/%d" % p) and
                    open("/proc/%d/stat" % p).read().rsplit(")", 1)[1].split()[0] != "Z"]
            if not kids:
                return
            time.sleep(1)


def main():
    import vllm
    seed, budget = int(sys.argv[1]), int(sys.argv[2])
    mods = [load(r, seed, budget) for r in ("R0", "R2")]
    real, lock, box = vllm.LLM, threading.Lock(), {}

    class Shared:
        def __init__(self, **kw):
            with lock:
                if "llm" not in box:
                    box["llm"] = real(**kw)

        def get_tokenizer(self):
            with lock:
                return box["llm"].get_tokenizer()

        def generate(self, prompts, sps):
            with lock:
                t = time.time(); o = box["llm"].generate(prompts, sps, use_tqdm=False); t = time.time() - t
                n = sum(len(x.outputs[0].token_ids) for x in o)
                print("%s gen %d prompts %d tokens %.0f s" % (time.strftime("%H:%M:%S"), len(prompts), n, t), flush=True)
                return o

    fake = types.ModuleType("vllm"); fake.LLM, fake.SamplingParams = Shared, vllm.SamplingParams
    # main() does "from vllm import LLM, SamplingParams"; the engine itself imports only submodules from its own process
    box["llm"] = real(model=mods[0].MODEL, dtype="bfloat16", max_model_len=16384, seed=seed,
                      gpu_memory_utilization=float(os.environ["OPD_GPU_UTIL"]),
                      tensor_parallel_size=int(os.environ.get("OPD_TP", "1")),
                      compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
    failed = []

    def go(m):
        try:
            m.main()
        except BaseException:
            failed.append(m.reward); traceback.print_exc()

    keep = sys.modules["vllm"]; fake.__path__ = keep.__path__; sys.modules["vllm"] = fake
    ts = [threading.Thread(target=go, args=(m,)) for m in mods]
    [t.start() for t in ts]; [t.join() for t in ts]
    sys.modules["vllm"] = keep
    print("PAIR_DONE failed=%s" % failed, flush=True)
    stop_children()
    sys.stdout.flush(); os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
