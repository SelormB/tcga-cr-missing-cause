"""Fair CPU baseline: a full node used as P independent single-core workers (the simulation is
embarrassingly parallel across replicates). Each worker is pinned to its own core, runs JAX on one
thread, compiles first (excluded), waits at a barrier, then runs its replicates. Throughput =
wall time of the timed phase / (P x reps per worker). Same code as the GPU run (05_sim_gpu.one_rep).
Usage: 11_bench_parallel.py --workers 64 --reps 2 [--ns 300,600,1000]
Writes $TCGA_OUT/bench/bench_cpu64par.csv and, with the GPU and 1-core files, bench_summary_fair.csv."""
import argparse, os, sys, time
import multiprocessing as mp


def worker(core, n, reps, barrier, q):
    os.sched_setaffinity(0, {core})
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    import importlib
    import jax, jax.numpy as jnp
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    S = importlib.import_module("05_sim_gpu")
    f = jax.jit(jax.vmap(lambda k, am, ld, ro: S.one_rep(k, n, am, ld, ro, 200, 0.10), in_axes=(0, None, None, None)))
    args = (jnp.float32(-1.5), jnp.float32(0.0), jnp.int32(1))
    jax.block_until_ready(f(jax.random.split(jax.random.PRNGKey(core), 1), *args))     # compile + warm-up
    barrier.wait()
    t0 = time.time()
    for r in range(reps):
        jax.block_until_ready(f(jax.random.split(jax.random.PRNGKey(100_000 + core * 100 + r), 1), *args))
    q.put((t0, time.time()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ns", default="300,600,1000")
    a = ap.parse_args()
    import pandas as pd
    out = os.path.join(os.environ.get("TCGA_OUT", "."), "bench"); os.makedirs(out, exist_ok=True)
    cores = sorted(os.sched_getaffinity(0))[: a.workers]
    print(f"{len(cores)} workers on cores {cores[0]}..{cores[-1]}", flush=True)
    ctx = mp.get_context("spawn"); rows = []
    for n in map(int, a.ns.split(",")):
        barrier = ctx.Barrier(len(cores)); q = ctx.Queue()
        ps = [ctx.Process(target=worker, args=(c, n, a.reps, barrier, q)) for c in cores]
        for p in ps: p.start()
        res = [q.get() for _ in ps]
        for p in ps: p.join()
        wall = max(t1 for _, t1 in res) - min(t0 for t0, _ in res)
        sec = wall / (len(cores) * a.reps)
        rows.append(dict(label="cpu64par", n=n, workers=len(cores), reps_timed=len(cores) * a.reps, wall_s=wall, sec_per_rep=sec))
        print(f"n={n}: {len(cores)} workers x {a.reps} reps in {wall:.1f}s -> {sec:.4f} s per replicate (node throughput)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "bench_cpu64par.csv"), index=False)
    fs = {l: os.path.join(out, f"bench_{l}.csv") for l in ["gpu", "cpu1", "cpu64par"]}
    if all(os.path.exists(x) for x in fs.values()):
        B = pd.concat([pd.read_csv(x) for x in fs.values()]).pivot(index="n", columns="label", values="sec_per_rep")
        B["gpu_vs_1core"] = B.cpu1 / B.gpu; B["gpu_vs_full_node"] = B.cpu64par / B.gpu
        for l in ["gpu", "cpu64par", "cpu1"]:
            B[f"hours_study_{l}"] = B[l] * 18 * 500 / 3600
        print("\n" + B.round(4).to_string(), flush=True); B.round(4).to_csv(os.path.join(out, "bench_summary_fair.csv"))


if __name__ == "__main__":
    main()
