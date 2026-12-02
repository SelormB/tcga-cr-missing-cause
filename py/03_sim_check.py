"""Simulation check of the nonparametric EM (true causes known).

Patients: age ~ N(62, 10) in [30, 90], 50% female, diagnosed 2000-2012.
Cancer hazard: piecewise in time, multiplied by step functions of 10 signal genes
  (high expression -> 1.8x, or 0.55x), all other genes null.
Other-cause hazard: 1.3 x US life-table hazard for the patient's age/sex/year.
Causes of death missing at random given time and age (older and later deaths more often unknown).
Compared:
  ORACLE     true causes (not available in practice)
  EM         nonparametric EM with life-table anchor (proposed)
  CENSOR     unknown-cause deaths treated as censored
  DROP       unknown-cause deaths removed
  CANCER     unknown-cause deaths counted as cancer deaths
Outputs: 5-year cancer-specific cumulative incidence (bias vs ORACLE) and gene screening
(BH 10%): false discovery proportion and power.
"""
import argparse, sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import npem


def simulate(rng, n, p, n_sig=10):
    age = np.clip(rng.normal(62, 10, n), 30, 90); sex = np.where(rng.uniform(size=n) < 0.5, "female", "male")
    dxy = rng.integers(2000, 2013, n).astype(float)
    X = rng.normal(size=(p, n))
    mult = np.ones(n)
    for j in range(n_sig):
        eff = 1.8 if j % 2 == 0 else 0.55
        mult *= np.where(X[j] > np.quantile(X[j], 0.5), eff, 1.0)
    mult /= np.exp(np.mean(np.log(mult)))
    dt = 0.02; tmax = 12.0
    C = rng.uniform(1, 10, n)
    T = np.full(n, np.inf); cause = np.zeros(n, int)
    alive = np.ones(n, bool); t = 0.0
    while t < tmax and alive.any():
        l1 = (0.22 if t < 2 else 0.09) * mult
        l2 = 1.3 * npem.pop_rate(age + t, sex, dxy + t)
        u = rng.uniform(size=n)
        ev = alive & (u < 1 - np.exp(-(l1 + l2) * dt))
        if ev.any():
            T[ev] = t + dt / 2
            cause[ev] = np.where(rng.uniform(size=ev.sum()) < (l1 / (l1 + l2))[ev], 1, 2)
            alive &= ~ev
        t += dt
    obs = np.minimum(T, C); status = np.where(T <= C, cause, 0)
    pm = 1 / (1 + np.exp(-(-1.2 + 0.12 * obs + 0.04 * (age - 62))))
    miss = (status > 0) & (rng.uniform(size=n) < pm)
    status_obs = np.where(miss, -1, status)
    return obs, status, status_obs, age, sex, dxy, X, n_sig


def fit_variant(variant, status_true, status_obs, D):
    E, P, kend, hT = D
    if variant == "ORACLE":
        s = status_true; keep = np.ones(len(s), bool)
    elif variant == "EM":
        s = status_obs; keep = np.ones(len(s), bool)
    elif variant == "CENSOR":
        s = np.where(status_obs == -1, 0, status_obs); keep = np.ones(len(s), bool)
    elif variant == "DROP":
        keep = status_obs != -1; s = status_obs
    elif variant == "CANCER":
        s = np.where(status_obs == -1, 1, status_obs); keep = np.ones(len(s), bool)
    lam1, rho, o, _ = npem.em(s[keep], E[keep], P[keep], kend[keep], hT[keep])
    e = (lam1[0][None, :] * E[keep]).sum(1)
    return lam1, rho, o, e, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--p", type=int, default=2000)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(100)
    grid = np.r_[np.arange(0, 10.01, 0.5), 30.0]
    V = ["ORACLE", "EM", "CENSOR", "DROP", "CANCER"]
    cif = {v: [] for v in V}; fdp = {v: [] for v in V}; power = {v: [] for v in V}; miss_share = []
    for r in range(a.reps):
        t0 = time.time()
        T, st, so, age, sex, dxy, X, n_sig = simulate(rng, a.n, a.p)
        D = npem.design(T, age, sex, dxy, grid)
        deaths = (st > 0).sum(); miss_share.append((so == -1).sum() / max(deaths, 1))
        for v in V:
            lam1, rho, o, e, keep = fit_variant(v, st, so, D)
            E, P = D[0][keep], D[1][keep]
            cif[v].append(npem.cum_incidence(lam1, rho, E, P, grid)[0])
            U, R = npem.gene_scores(X[:, keep], o, e)
            z, pv = npem.permutation_z(U, o - e)
            if v == "EM" and r == 0:                     # check the variance formula against real permutations
                pp = npem.permutation_pvalues(U, R, o - e, B=a.B, rng=np.random.default_rng(r))
                big = pv > 5.0 / a.B
                print(f"  check: permutation vs formula p-values, genes with p > {5.0/a.B:.4f}: "
                      f"max |difference| {np.max(np.abs(pp[big] - pv[big])):.4f}, correlation {np.corrcoef(pp, pv)[0,1]:.4f}", flush=True)
            sel = npem.bh(pv) < 0.10
            true = np.zeros(a.p, bool); true[:n_sig] = True
            fdp[v].append((sel & ~true).sum() / max(sel.sum(), 1)); power[v].append((sel & true).sum() / n_sig)
        print(f"rep {r+1}: deaths={deaths}, unknown cause {miss_share[-1]:.0%}; 5y cancer CIF "
              + "  ".join(f"{v}={cif[v][-1]:.3f}" for v in V) + f"  ({time.time()-t0:.0f}s)", flush=True)
    print("\n" + "=" * 90)
    print(f"{a.reps} replicates, n={a.n}, p={a.p}; unknown-cause share of deaths: mean {np.mean(miss_share):.0%}")
    print(f"{'method':8s} {'5y CIF bias vs ORACLE':>22s} {'RMSE':>8s} {'FDP (BH 10%)':>13s} {'power':>7s}")
    for v in V:
        b = np.array(cif[v]) - np.array(cif["ORACLE"])
        print(f"{v:8s} {b.mean():+22.4f} {np.sqrt((b**2).mean()):8.4f} {np.mean(fdp[v]):13.3f} {np.mean(power[v]):7.3f}")


if __name__ == "__main__":
    main()
