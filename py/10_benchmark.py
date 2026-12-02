"""Fair timing of the simulation code: the SAME JAX program (05_sim_gpu.one_rep: simulate, 6 methods,
200 bootstrap EM fits each, 2,000-gene screen) on the GPU, on a full CPU node, and on one CPU core.
Compilation is excluded (a warm-up batch runs first). Usage:
  10_benchmark.py --label gpu|cpu64|cpu1 --batch 20 --nbatch 5
Writes $TCGA_OUT/bench/bench_<label>.csv: n, seconds per replicate."""
import argparse, importlib, os, sys, time
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
S = importlib.import_module("05_sim_gpu")
ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True); ap.add_argument("--batch", type=int, default=20)
ap.add_argument("--nbatch", type=int, default=5); ap.add_argument("--ns", default="300,600,1000")
a = ap.parse_args()
out = os.path.join(os.environ.get("TCGA_OUT", "."), "bench"); os.makedirs(out, exist_ok=True)
print("devices:", jax.devices(), "| cores visible:", len(os.sched_getaffinity(0)), flush=True)
rows = []
for n in map(int, a.ns.split(",")):
    f = jax.jit(jax.vmap(lambda k, am, ld, ro: S.one_rep(k, n, am, ld, ro, 200, 0.10), in_axes=(0, None, None, None)))
    args = (jnp.float32(-1.5), jnp.float32(0.0), jnp.int32(1))
    keys = lambda b: jax.random.split(jax.random.PRNGKey(10_000 + b), a.batch)
    t0 = time.time(); jax.block_until_ready(f(keys(0), *args)); tc = time.time() - t0
    t0 = time.time()
    for b in range(a.nbatch):
        jax.block_until_ready(f(keys(b + 1), *args))
    sec = (time.time() - t0) / (a.batch * a.nbatch)
    rows.append(dict(label=a.label, n=n, reps_timed=a.batch * a.nbatch, sec_per_rep=sec, first_batch_incl_compile=tc))
    print(f"{a.label} n={n}: {sec:.3f} s per replicate ({a.batch * a.nbatch} timed; first batch incl. compile {tc:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(out, f"bench_{a.label}.csv"), index=False)
fs = [os.path.join(out, f"bench_{l}.csv") for l in ["gpu", "cpu64", "cpu1"]]
if all(os.path.exists(x) for x in fs):
    B = pd.concat([pd.read_csv(x) for x in fs]).pivot(index="n", columns="label", values="sec_per_rep")
    B["gpu_vs_1core"] = B.cpu1 / B.gpu; B["gpu_vs_64core_node"] = B.cpu64 / B.gpu
    B["hours_full_study_gpu"] = B.gpu * 18 * 500 / 3600; B["hours_full_study_64core"] = B.cpu64 * 18 * 500 / 3600
    B["hours_full_study_1core"] = B.cpu1 * 18 * 500 / 3600
    print("\n", B.round(3).to_string()); B.round(4).to_csv(os.path.join(out, "bench_summary.csv"))
