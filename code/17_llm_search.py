"""E7b (notes/openproblems_denoise_icml_plan.md): LLM program evolution with the reward swapped.

A minimal AlphaEvolve/OpenEvolve-style loop with a frozen open model (Qwen3-8B, revision b968826, vLLM, non-thinking
mode, temperature 0.7, top-p 0.8): start from the MAGIC seed code of TTT-Discover (examples/denoising/utils.py
MAGIC_FUNC), keep an archive of every evaluated program, and in each round ask the model to improve a parent drawn
from the archive (probability 0.7: uniformly among the 8 best valid programs under the run's reward; otherwise
uniformly among all valid programs). The prompt is TTT-Discover's denoising prompt (examples/denoising/prompt.py,
including its evaluation code and hints) with only the reward description and evaluation function swapped:
    R0  platform metric (TTT-Discover's own reward, verbatim prompt)
    R2  rescaled log-MSE (U2): the evaluation function shown is the rescaled one
Every candidate is scored on all criteria (R0, R1 = U1, R2 = U2, reversed Poisson) on the pancreas_v1 split with
seed 42 (TTT-Discover's reward split) in a separate process with a 400 s limit and 2 threads; TTT-Discover's
validity constraint (normalised reversed Poisson >= 0.97) applies to both rewards.
Writes out/e7b/<reward>_s<seed>.jsonl (one line per candidate) and <reward>_s<seed>_best.py.
Usage: 17_llm_search.py <R0|R2> <seed> [budget=1500]     (CUDA_VISIBLE_DEVICES selects the GPU)
"""
import os, sys, json, re, time, random, subprocess, tempfile, textwrap
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("OPD_ROOT", "/data/hxr/openproblems_denoise")
HERE = os.path.dirname(os.path.abspath(__file__))
# E7c (prereg_e7c, 12-15): same loop with another model; OPD_MODEL and OPD_OUT default to the E7b settings
MODEL = os.environ.get("OPD_MODEL", "/dev/shm/hxr_opd/Qwen3-8B")
PY = os.path.join(ROOT, "env", "bin", "python")
reward, seed = sys.argv[1], int(sys.argv[2])
budget = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
out_dir = os.path.join(ROOT, "out", os.environ.get("OPD_OUT", "e7b")); os.makedirs(out_dir, exist_ok=True)
log_path = os.path.join(out_dir, "%s_s%d.jsonl" % (reward, seed))
import ast  # noqa: E402
_EX = os.path.join(ROOT, "src", "discover", "examples", "denoising")
# read TTT-Discover's prompt and function sources as text (importing utils.py needs scanpy etc., absent in the vLLM env)
SYSTEM_PROMPT = ast.literal_eval(open(os.path.join(_EX, "prompt.py")).read().split("SYSTEM_PROMPT = ", 1)[1].strip())
_usrc = open(os.path.join(_EX, "utils.py")).read()
_fn = {n.name: ast.get_source_segment(_usrc, n) for n in ast.parse(_usrc).body if isinstance(n, ast.FunctionDef)}
MAGIC_FUNC, EVALUATE_MSE_FUNC, EVALUATE_POISSON_FUNC = _fn["magic_denoise"], _fn["evaluate_mse"], _fn["evaluate_poisson"]

RESCALED_MSE_FUNC = textwrap.dedent('''
def evaluate_mse(test_data, denoised):
    """Rescaled log-MSE (Batson et al. 2019, Prop. 3): the denoised profile is converted to the depth of the
    held-out molecules before the log-normalised comparison."""
    test_X = scprep.utils.toarray(test_data).astype(np.float64)
    denoised_X = np.asarray(denoised, dtype=np.float64)
    N = test_X.sum(1)                                   # held-out depth of each cell
    s = 10000.0 / np.maximum(N, 1)                      # CP10k scale at that depth
    p = denoised_X / denoised_X.sum(1, keepdims=True)   # denoised expression proportions
    # target = E[log1p(s * Y)], Y ~ Binomial(N, p), computed exactly per entry
    target = expected_log1p_binomial(N, p, s)
    return np.mean((np.log1p(s[:, None] * test_X) - target) ** 2)
''').strip()


def build_prompt(parent):
    p = SYSTEM_PROMPT.replace("<<<EVALUATE_POISSON_FUNC>>>", EVALUATE_POISSON_FUNC)
    if reward == "R0":
        p = p.replace("<<<EVALUATE_MSE_FUNC>>>", EVALUATE_MSE_FUNC)
        mname = "MSE"
    else:
        p = p.replace("<<<EVALUATE_MSE_FUNC>>>", RESCALED_MSE_FUNC)
        p = p.replace("1. **MSE** - Mean Squared Error in log-normalized space",
                      "1. **MSE** - Mean Squared Error in log-normalized space, after rescaling the denoised profile "
                      "to the held-out depth")
        mname = "rescaled MSE"
    code = parent["code"].strip()
    metrics = "%s: %.6f, Poisson: %.6f" % (mname, parent[reward], parent["pois"])
    return (p + "\nHere is the current implementation:\n```python\n" + code + "\n```\n\nYou are iteratively "
            "improving the denoising algorithm.\nCurrent metrics (lower is better): " + metrics +
            "\n\nReason about how you could improve this approach.\n\nWrite your improved `magic_denoise` function.")


def extract(text):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, flags=re.S)
    blocks = [b for b in blocks if "def magic_denoise" in b]
    return blocks[-1] if blocks else None


def evaluate(code):
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=os.path.join(ROOT, "tmp"), delete=False) as f:
        f.write(code); path = f.name
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               NUMPY_MADVISE_HUGEPAGE="0", CUDA_VISIBLE_DEVICES="")
    t0 = time.time()
    try:
        r = subprocess.run([PY, os.path.join(HERE, "17b_eval_candidate.py"), path], capture_output=True, text=True,
                           timeout=400, env=env)
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
        res = json.loads(line[-1][7:]) if line else dict(ok=False, msg=(r.stderr or r.stdout)[-400:])
    except subprocess.TimeoutExpired:
        res = dict(ok=False, msg="timeout")
    finally:
        os.unlink(path)
    res["sec"] = time.time() - t0
    return res


def main():
    from vllm import LLM, SamplingParams
    random.seed(seed)
    # 12-08: other users now hold ~10 GB on every GPU, so the same bf16 model can be split over two GPUs
    # (OPD_TP=2, OPD_GPU_UTIL=0.6); weights, sampling and prompts are unchanged
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=16384, seed=seed,
              gpu_memory_utilization=float(os.environ.get("OPD_GPU_UTIL", "0.85")),
              tensor_parallel_size=int(os.environ.get("OPD_TP", "1")),
              # E7c (12-15): torch.compile fails in the rebuilt env ("Source mismatch for collections.abc"); CUDA graphs
              # without compilation (OPD_CG=1) give the speed back; changes speed only
              **({"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}}
                 if os.environ.get("OPD_CG", "0") == "1" else {}))
    tok = llm.get_tokenizer()
    archive = []
    if os.path.exists(log_path):  # resume
        archive = [json.loads(l) for l in open(log_path)]
    if not archive:
        root = dict(id=0, parent=None, code=MAGIC_FUNC, **evaluate(MAGIC_FUNC))
        assert root.get("ok") and root.get("valid"), root
        archive.append(root); open(log_path, "a").write(json.dumps(root) + "\n")
    pool = ThreadPoolExecutor(max_workers=12)
    while len(archive) < budget + 1:
        valid = [a for a in archive if a.get("ok") and a.get("valid")]
        top = sorted(valid, key=lambda a: a[reward])[:8]
        batch = min(32, budget + 1 - len(archive))
        parents = [random.choice(top) if random.random() < 0.7 else random.choice(valid) for _ in range(batch)]
        prompts = [tok.apply_chat_template([{"role": "user", "content": build_prompt(p)}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for p in parents]
        # one sampling seed per candidate (a shared seed makes identical prompts give identical programs)
        sps = [SamplingParams(temperature=0.7, top_p=0.8, max_tokens=6144, seed=seed * 1_000_003 + len(archive) + i)
               for i in range(len(prompts))]
        outs = llm.generate(prompts, sps)
        codes = [extract(o.outputs[0].text) for o in outs]
        futs = [pool.submit(evaluate, c) if c else None for c in codes]
        for p, c, f, o in zip(parents, codes, futs, outs):
            res = f.result() if f else dict(ok=False, msg="no code block")
            rec = dict(id=len(archive), parent=p["id"], code=c, n_tokens=len(o.outputs[0].token_ids), **res)
            archive.append(rec); open(log_path, "a").write(json.dumps(rec) + "\n")
        valid = [a for a in archive if a.get("ok") and a.get("valid")]
        best = min(valid, key=lambda a: a[reward])
        print("%s %5d evaluated, %4d valid, best %s %.6f (R0 %.5f R1 %.5f R2 %.5f)" % (
            time.strftime("%H:%M"), len(archive) - 1, len(valid) - 1, reward, best[reward], best["R0"], best["R1"],
            best["R2"]), flush=True)
    valid = [a for a in archive if a.get("ok") and a.get("valid")]
    best = min(valid, key=lambda a: a[reward])
    open(os.path.join(out_dir, "%s_s%d_best.py" % (reward, seed)), "w").write(best["code"])
    print("DONE", reward, seed, best["id"], {k: best[k] for k in ("R0", "R1", "R2", "pois_norm")}, flush=True)


if __name__ == "__main__":
    main()
