"""Full simulation study of the nonparametric competing-risks EM, batched on the GPU (JAX).

Each replicate (all on the device, vectorised over replicates with vmap):
  patients  age ~ N(64, 10) in [30, 90], 50% female, diagnosed 2000-2012, 30% late stage (x2.2 cancer hazard)
  genes     p = 2000 standard normal; 20 change the CANCER hazard (x1.6 or x1/1.6 when above 0),
            20 others change only the OTHER-CAUSE hazard (same sizes), 1960 are null
  hazards   cancer: 0.22/yr for 2 years then 0.09/yr, times stage and gene effects
            other : rho(t) x US life-table hazard, times gene effects; rho = 1, or 3 for 2 years then 1.5
  censoring uniform 1-10 years
  cause of death missing: P = expit(a + 0.12 T + 0.04 (age - 62)) for other-cause deaths and
            delta_true times that for cancer deaths (capped at 1); delta_true = 1 is missing at random,
            0.5 or 2 is missing not at random (this delta is exactly the EM's sensitivity parameter)
Methods (cause handling):
  ORACLE true causes | EM (proposed, MAR) | EM_DELTA (EM told the true delta: the sensitivity analysis
  at the right value) | CENSOR unknown -> censored | DROP unknown removed | CANCER unknown -> cancer
Per replicate and method:
  5-year cancer-specific cumulative incidence + 95% Poisson-bootstrap CI (B weights, all on the GPU)
  stage-stratified rank-score gene screen (exact within-stage permutation moments), BH 10%:
  discoveries, false discoveries (any gene without a cancer effect), cancer genes found,
  other-cause genes wrongly found.
Truth: the 5-year incidence from 400,000 simulated patients without censoring, per setting.
Output: one CSV per setting in --outdir (resumable: finished settings are skipped).
"""
import argparse, itertools, os, sys, time, zlib
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

jax.config.update("jax_enable_x64", False)
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = np.r_[np.arange(0, 10.01, 0.5), 40.0].astype(np.float32)
K = len(GRID) - 1
P_GENES, N_CANCER, N_OTHER = 2000, 20, 20
EFF = 1.6
METHODS = ["ORACLE", "EM", "EM_DELTA", "CENSOR", "DROP", "CANCER"]

# ---------------------------------------------------------------- life table on the device
_d = pd.read_csv(os.path.join(HERE, "..", "data", "survexp_us.csv"))
_ages = np.sort(_d.age.unique()); _years = np.sort(_d.year.unique())
_A = np.zeros((len(_ages), 2, len(_years)), np.float32)
_A[_d.age.values.astype(int), (_d.sex == "female").values.astype(int), np.searchsorted(_years, _d.year.values)] = _d.rate_per_year.values
LT = jnp.asarray(_A); LT_YEARS = jnp.asarray(_years, jnp.float32)


def pop_rate(age, female, year):
    a = jnp.clip(jnp.floor(age), 0, LT.shape[0] - 1).astype(jnp.int32)
    y = jnp.clip(jnp.searchsorted(LT_YEARS, jnp.floor(year), side="right") - 1, 0, LT.shape[2] - 1)
    return LT[a, female, y]


def rho_true(t, rho_mode):
    return jnp.where(rho_mode == 1, jnp.where(t < 2, 3.0, 1.5), 1.0)


# ---------------------------------------------------------------- data generation
def gene_logmult(X):
    """X [p, n] -> log multipliers for the cancer and other-cause hazards."""
    up = jnp.log(EFF) * (jnp.arange(N_CANCER) % 2 == 0) - jnp.log(EFF) * (jnp.arange(N_CANCER) % 2 == 1)
    lc = ((X[:N_CANCER] > 0) * up[:, None]).sum(0)
    lo = ((X[N_CANCER:N_CANCER + N_OTHER] > 0) * up[:, None]).sum(0)
    return lc, lo


def simulate_one(key, n, p, a_miss, logdelta, rho_mode, censor=True):
    k = jax.random.split(key, 9)
    age = jnp.clip(64 + 10 * jax.random.normal(k[0], (n,)), 30, 90)
    female = (jax.random.uniform(k[1], (n,)) < 0.5).astype(jnp.int32)
    dxy = jax.random.randint(k[2], (n,), 2000, 2013).astype(jnp.float32)
    late = (jax.random.uniform(k[3], (n,)) < 0.3).astype(jnp.int32)
    X = jax.random.normal(k[4], (p, n))
    lc, lo = gene_logmult(X)
    mc = jnp.exp(lc) * jnp.where(late == 1, 2.2, 1.0); mo = jnp.exp(lo)
    dt, steps = 0.02, 600

    def step(carry, j):
        T, cause, alive = carry
        t = j * dt
        l1 = jnp.where(t < 2, 0.22, 0.09) * mc
        l2 = rho_true(t, rho_mode) * pop_rate(age + t, female, dxy + t) * mo
        kk = jax.random.fold_in(k[5], j)
        u1, u2 = jax.random.uniform(kk, (2, n))
        ev = alive & (u1 < 1 - jnp.exp(-(l1 + l2) * dt))
        c = jnp.where(u2 < l1 / (l1 + l2), 1, 2)
        T = jnp.where(ev, t + dt / 2, T); cause = jnp.where(ev, c, cause)
        return (T, cause, alive & ~ev), None

    (T, cause, _), _ = jax.lax.scan(step, (jnp.full(n, 99.0), jnp.zeros(n, jnp.int32), jnp.ones(n, bool)), jnp.arange(steps))
    if not censor:
        return T, cause
    C = jax.random.uniform(k[6], (n,), minval=1.0, maxval=10.0)
    obs = jnp.minimum(T, C); status = jnp.where(T <= C, cause, 0)
    pm = jax.nn.sigmoid(a_miss + 0.12 * obs + 0.04 * (age - 62))
    pm = jnp.minimum(pm * jnp.where(status == 1, jnp.exp(logdelta), 1.0), 1.0)   # delta = ratio P(miss|cancer)/P(miss|other)
    miss = (status > 0) & (jax.random.uniform(k[7], (n,)) < pm)
    status_obs = jnp.where(miss, -1, status)
    return obs, status, status_obs, age, female, dxy, late, X


# ---------------------------------------------------------------- design, EM, incidence, screen
G = jnp.asarray(GRID)


def design(T, age, female, dxy):
    E = jnp.clip(jnp.minimum(T[:, None], G[None, 1:]) - G[None, :-1], 0, None)
    lo = G[None, :-1]; w = jnp.clip(jnp.minimum(T[:, None], G[None, 1:]) - lo, 0, None)
    P = jnp.zeros_like(E)
    for j in range(8):
        s = lo + (j + 0.5) / 8 * w
        P = P + w / 8 * pop_rate(age[:, None] + s, female[:, None], dxy[:, None] + s)
    kend = jnp.clip(jnp.searchsorted(G, T, side="right") - 1, 0, K - 1)
    hT = pop_rate(age + T, female, dxy + T)
    return E, P, jax.nn.one_hot(kend, K), hT


def em(status, w, E, P, Kh, hT, Gh, delta=1.0, iters=300):
    """Weighted self-consistency EM. Gh [n, S] one-hot strata (cancer hazard per stratum).
    Returns lam1 [S, K], rho [K], o [n] (expected cancer event)."""
    unk = (status == -1).astype(jnp.float32); c1 = (status == 1).astype(jnp.float32); c2 = (status == 2).astype(jnp.float32)
    Eg = jnp.einsum("i,is,ik->sk", w, Gh, E); Pk = jnp.einsum("i,ik->k", w, P)

    def body(_, q):
        m1 = jnp.einsum("i,is,ik->sk", w * (c1 + unk * q), Gh, Kh)
        m2 = jnp.einsum("i,ik->k", w * (c2 + unk * (1 - q)), Kh)
        lam1 = m1 / jnp.maximum(Eg, 1e-12); rho = m2 / jnp.maximum(Pk, 1e-12)
        a = delta * (Gh @ lam1 * Kh).sum(1); b = (Kh @ rho) * hT
        return jnp.where(unk > 0, a / jnp.maximum(a + b, 1e-30), 0.0)

    q = jax.lax.fori_loop(0, iters, body, 0.5 * unk)
    m1 = jnp.einsum("i,is,ik->sk", w * (c1 + unk * q), Gh, Kh)
    m2 = jnp.einsum("i,ik->k", w * (c2 + unk * (1 - q)), Kh)
    lam1 = m1 / jnp.maximum(Eg, 1e-12); rho = m2 / jnp.maximum(Pk, 1e-12)
    return lam1, rho, c1 + unk * q


def cif5(lam1, rho, w, E, P):
    """Pooled (one stratum) 5-year cancer-specific cumulative incidence."""
    hbar = jnp.einsum("i,ik->k", w, P) / jnp.maximum(jnp.einsum("i,ik->k", w, E), 1e-12)
    h1 = lam1[0, :10]; h = h1 + rho[:10] * hbar[:10]
    pe = 1 - jnp.exp(-h * 0.5)
    S = jnp.concatenate([jnp.ones(1), jnp.cumprod(1 - pe)[:-1]])
    return (S * pe * jnp.where(h > 0, h1 / jnp.maximum(h, 1e-30), 0.0)).sum()


def bh(p):
    m = p.shape[0]; o = jnp.argsort(p); ps = p[o]
    adj = ps * m / jnp.arange(1, m + 1)
    adj = jnp.flip(jax.lax.cummin(jnp.flip(adj)))
    return jnp.zeros(m).at[o].set(jnp.minimum(adj, 1.0))


def screen(X, keepw, o, e, Gh):
    """Stage-stratified rank score with exact within-stratum permutation moments.
    keepw: 1 for patients in the analysis, 0 for dropped (DROP); dropped patients get r = 0 and
    are excluded from the ranks and moments."""
    big = 1e6
    Xk = jnp.where(keepw[None, :] > 0, X, big)                  # dropped patients ranked last, then removed
    R = jnp.argsort(jnp.argsort(Xk, axis=1), axis=1).astype(jnp.float32) + 1
    nk = keepw.sum()
    R = jnp.where(keepw[None, :] > 0, R - (nk + 1) / 2, 0.0)
    R = R / jnp.sqrt((R ** 2).sum(1, keepdims=True))
    r = (o - e) * keepw
    U = R @ r
    mean = jnp.zeros(X.shape[0]); var = jnp.zeros(X.shape[0])
    for s in range(Gh.shape[1]):
        ws = Gh[:, s] * keepw; ns = ws.sum()
        Rs_sum = R @ ws; rbar = (r * ws).sum() / jnp.maximum(ns, 1)
        mean = mean + Rs_sum * rbar
        ssR = (R ** 2) @ ws - Rs_sum ** 2 / jnp.maximum(ns, 1)
        ssr = ((r - rbar) ** 2 * ws).sum()
        var = var + jnp.where(ns > 1, ssR * ssr / jnp.maximum(ns - 1, 1), 0.0)
    z = (U - mean) / jnp.sqrt(jnp.maximum(var, 1e-30))
    return 2 * norm.sf(jnp.abs(z))


def method_status(m, st_true, st_obs):
    if m == "ORACLE":
        return st_true, jnp.ones_like(st_obs, dtype=jnp.float32)
    if m in ("EM", "EM_DELTA"):
        return st_obs, jnp.ones_like(st_obs, dtype=jnp.float32)
    if m == "CENSOR":
        return jnp.where(st_obs == -1, 0, st_obs), jnp.ones_like(st_obs, dtype=jnp.float32)
    if m == "DROP":
        return st_obs, (st_obs != -1).astype(jnp.float32)
    if m == "CANCER":
        return jnp.where(st_obs == -1, 1, st_obs), jnp.ones_like(st_obs, dtype=jnp.float32)


def one_rep(key, n, a_miss, logdelta, rho_mode, B, fdr):
    obs, st, so, age, female, dxy, late, X = simulate_one(key, n, P_GENES, a_miss, logdelta, rho_mode)
    E, P, Kh, hT = design(obs, age, female, dxy)
    G1 = jnp.ones((n, 1)); G2 = jax.nn.one_hot(late, 2)
    wb = jax.random.poisson(jax.random.fold_in(key, 7), 1.0, (B, n)).astype(jnp.float32)
    is_c = jnp.arange(P_GENES) < N_CANCER
    is_o = (jnp.arange(P_GENES) >= N_CANCER) & (jnp.arange(P_GENES) < N_CANCER + N_OTHER)
    out = {"deaths": (st > 0).sum(), "unknown": (so == -1).sum()}
    for m in METHODS:
        s, keep = method_status(m, st, so)
        dlt = jnp.exp(logdelta) if m == "EM_DELTA" else 1.0
        lam1, rho, _ = em(s, keep, E, P, Kh, hT, G1, dlt)
        c = cif5(lam1, rho, keep, E, P)
        cb = jax.vmap(lambda w: cif5(*em(s, w * keep, E, P, Kh, hT, G1, dlt)[:2], w * keep, E, P))(wb)
        lo, hi = jnp.percentile(cb, jnp.array([2.5, 97.5]))
        lam2, _, o = em(s, keep, E, P, Kh, hT, G2, dlt)
        e = ((G2 @ lam2) * E).sum(1)
        sel = bh(screen(X, keep, o, e, G2)) < fdr
        out.update({f"{m}_cif": c, f"{m}_lo": lo, f"{m}_hi": hi, f"{m}_disc": sel.sum(),
                    f"{m}_false": (sel & ~is_c).sum(), f"{m}_tp": (sel & is_c).sum(), f"{m}_otherfound": (sel & is_o).sum()})
    return out


def truth(a_rho, key, N=400_000, chunk=50_000):
    f = jax.jit(lambda k: simulate_one(k, chunk, N_CANCER + N_OTHER, 0.0, 0.0, a_rho, censor=False))
    hits = 0
    for j in range(N // chunk):
        T, cause = f(jax.random.fold_in(key, j))
        hits += int(((T <= 5) & (cause == 1)).sum())
    return hits / N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--fdr", type=float, default=0.10)
    ap.add_argument("--outdir", default=os.path.join(os.environ.get("TCGA_OUT", "."), "sim"))
    ap.add_argument("--minutes", type=float, default=1e9, help="stop cleanly before this many minutes")
    ap.add_argument("--only", default="", help="comma list of setting ids to run (default all)")
    ap.add_argument("--quick", action="store_true", help="tiny run for testing")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    t_start = time.time()
    print("JAX devices:", jax.devices(), flush=True)
    ns = [300, 600, 1000]
    miss = {"low": -2.6, "mid": -1.5, "high": -0.6}
    mech = {"MAR": 0.0, "MNAR0.5": float(np.log(0.5)), "MNAR2": float(np.log(2.0))}
    rhos = {"rho1": 0, "rho3": 1}
    settings = [(f"n{n}_{mi}_{me}_{ro}", n, miss[mi], mech[me], rhos[ro])
                for n, mi, me, ro in itertools.product(ns, miss, mech, rhos)]
    if a.only:
        keep = set(a.only.split(",")); settings = [s for s in settings if s[0] in keep]
    if a.quick:
        settings = settings[:1]; a.reps, a.batch, a.B = 4, 2, 20
    tr = {}
    tpath = os.path.join(a.outdir, "truth.csv")
    if os.path.exists(tpath):
        tr = dict(pd.read_csv(tpath).values)
    for ro, code in rhos.items():
        if ro not in tr:
            tr[ro] = truth(code, jax.random.PRNGKey(999 + code), N=50_000 if a.quick else 400_000)
            pd.DataFrame(list(tr.items()), columns=["rho", "cif5_true"]).to_csv(tpath, index=False)
    print("true 5-year incidence:", tr, flush=True)
    FN = {}
    for sid, n, am, ld, ro in settings:
        path = os.path.join(a.outdir, f"{sid}.csv")
        if os.path.exists(path) and not a.quick:
            continue
        if (time.time() - t_start) / 60 > a.minutes:
            print("time budget reached; resubmit to continue", flush=True); return 2
        t0 = time.time()
        if n not in FN:                                   # one compiled function per sample size
            FN[n] = jax.jit(jax.vmap(lambda k, am_, ld_, ro_, n=n: one_rep(k, n, am_, ld_, ro_, a.B, a.fdr),
                                     in_axes=(0, None, None, None)))
        f = lambda keys: FN[n](keys, jnp.float32(am), jnp.float32(ld), jnp.int32(ro))
        rows = []
        base = jax.random.PRNGKey(100)
        for b0 in range(0, a.reps, a.batch):
            keys = jax.vmap(lambda j: jax.random.fold_in(jax.random.fold_in(base, zlib.crc32(sid.encode()) % 100000), j))(jnp.arange(b0, b0 + a.batch))
            res = jax.device_get(f(keys))
            rows.append(pd.DataFrame({k: np.asarray(v) for k, v in res.items()}))
        df = pd.concat(rows, ignore_index=True)
        df["setting"] = sid; df["truth"] = tr["rho3" if ro == 1 else "rho1"]
        df.to_csv(path, index=False)
        print(f"{sid}: {len(df)} reps in {time.time()-t0:.0f}s; unknown share {df.unknown.sum()/df.deaths.sum():.2f}; "
              f"EM bias {np.mean(df.EM_cif - df.truth):+.4f}  CENSOR bias {np.mean(df.CENSOR_cif - df.truth):+.4f}", flush=True)
    print("ALL SETTINGS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
