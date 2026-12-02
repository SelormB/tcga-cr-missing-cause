"""Nonparametric competing risks with a partly missing cause of death,
anchored on population (life-table) mortality.

Hazards, all nonparametric in time (piecewise constant on a grid of intervals k;
as the grid refines this is the usual nonparametric hazard estimator):
  cancer death        lambda_1(t)                       unrestricted
  death of other causes  rho(t) * h_pop,i(t)            h_pop,i from the US life table for
                                                        patient i's age, sex and calendar year;
                                                        rho(t) unrestricted (excess / deficit of
                                                        natural mortality in cancer patients)
Missing cause (MAR given time, age, sex, year): self-consistency EM
  E-step  q_i = lambda_1(T_i) / ( lambda_1(T_i) + rho(T_i) * h_pop,i(T_i) )
  M-step  lambda_1,k = (known cancer deaths in k + sum q_i) / person-time in k
          rho_k      = (known other deaths in k + sum (1 - q_i)) / expected population deaths in k
Gene screening: rank score statistic U_g = sum_i (o_i - e_i) * centred rank_g(i), with
o_i = cancer event (known 1 / unknown q_i) and e_i = cumulative cancer hazard exposure under the
pooled fit; p-values from permutations of the ranks (exact, distribution-free, shared by all genes
because every gene's centred ranks are a permutation of the same numbers when there are no ties).
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_RT = None


def pop_rate(age, sex, year):
    """Annual all-cause population hazard (US life table, survival::survexp.us)."""
    global _RT
    if _RT is None:
        import pandas as pd
        d = pd.read_csv(os.path.join(HERE, "..", "data", "survexp_us.csv"))
        ages = np.sort(d.age.unique()); years = np.sort(d.year.unique())
        A = np.zeros((len(ages), 2, len(years)))
        A[d.age.values.astype(int), (d.sex == "female").values.astype(int),
          np.searchsorted(years, d.year.values)] = d.rate_per_year.values
        _RT = (A, ages, years)
    A, ages, years = _RT
    a = np.clip(np.floor(age).astype(int), ages[0], ages[-1])
    y = np.clip(np.searchsorted(years, np.floor(year), side="right") - 1, 0, len(years) - 1)
    s = (np.asarray(sex) == "female").astype(int)
    return A[a, s, y]


def design(T, age, sex, dxyear, grid):
    """Per patient x interval: person-time E[i,k], expected population deaths P[i,k]
    (integral of h_pop over the patient's time at risk in k), interval of the end time,
    and h_pop at the end time."""
    n, K = len(T), len(grid) - 1
    E = np.clip(np.minimum(T[:, None], grid[None, 1:]) - grid[None, :-1], 0, None)
    P = np.zeros((n, K))
    for k in range(K):                                   # 8-point midpoint rule inside each interval
        lo, hi = grid[k], np.minimum(T, grid[k + 1])
        w = np.clip(hi - lo, 0, None)
        for j in range(8):
            s = lo + (j + 0.5) / 8 * w
            P[:, k] += w / 8 * pop_rate(age + s, sex, dxyear + s)
    kend = np.clip(np.searchsorted(grid, T, side="right") - 1, 0, K - 1)
    hT = pop_rate(age + T, sex, dxyear + T)
    return E, P, kend, hT


def em(status, E, P, kend, hT, groups=None, maxit=500, tol=1e-10, delta=1.0):
    """status: 0 censored, 1 cancer death, 2 other death, -1 died of unknown cause.
    groups: optional int array (e.g. gene expression strata): lambda_1 separate per group,
    rho shared (other-cause mortality does not depend on the tumour).
    delta: MNAR sensitivity. Odds that an unknown-cause death was a cancer death are delta times
    the odds implied by the hazards (delta = 1 is MAR; delta > 1 means cancer deaths are more
    likely than other deaths to have the cause unrecorded).
    Returns lam1[G,K], rho[K], q[n] (P(cancer death) for unknown-cause deaths; 1/0 for known)."""
    n, K = E.shape
    g = np.zeros(n, int) if groups is None else np.asarray(groups)
    G = g.max() + 1
    onehot = np.eye(G)[g]                               # [n, G]
    Eg = onehot.T @ E                                   # person-time per group x interval
    Pk = P.sum(0)
    unk = status == -1
    d1 = np.zeros((G, K)); np.add.at(d1, (g[status == 1], kend[status == 1]), 1.0)
    d2 = np.bincount(kend[status == 2], minlength=K).astype(float)
    q = np.full(n, 0.5)
    for it in range(maxit):
        m1 = d1.copy(); np.add.at(m1, (g[unk], kend[unk]), q[unk])
        m2 = d2 + np.bincount(kend[unk], weights=1 - q[unk], minlength=K)
        lam1 = m1 / np.maximum(Eg, 1e-12)
        rho = m2 / np.maximum(Pk, 1e-12)
        a = delta * lam1[g[unk], kend[unk]]; b = rho[kend[unk]] * hT[unk]
        q_new = q.copy(); q_new[unk] = a / np.maximum(a + b, 1e-300)
        if np.max(np.abs(q_new - q)) < tol:
            q = q_new; break
        q = q_new
    out = np.where(status == 1, 1.0, 0.0); out[unk] = q[unk]
    return lam1, rho, out, it + 1


def cum_incidence(lam1, rho, E, P, grid, groups=None, t_eval=5.0):
    """Cancer-specific cumulative incidence by t_eval per group (Aalen-Johansen on the
    interval grid; other-cause hazard = rho_k x the group's mean population hazard in k)."""
    n, K = E.shape
    g = np.zeros(n, int) if groups is None else np.asarray(groups)
    G = lam1.shape[0]
    out = np.zeros(G)
    for gg in range(G):
        sel = g == gg
        hbar = P[sel].sum(0) / np.maximum(E[sel].sum(0), 1e-12)
        S, F = 1.0, 0.0
        for k in range(K):
            if grid[k] >= t_eval:
                break
            dt = min(grid[k + 1], t_eval) - grid[k]
            h1, h2 = lam1[gg, k], rho[k] * hbar[k]
            h = h1 + h2
            p_event = 1 - np.exp(-h * dt)
            F += S * p_event * (h1 / h if h > 0 else 0)
            S *= 1 - p_event
        out[gg] = F
    return out


def gene_scores(X, o, e):
    """Rank score statistic per gene. X [G, n] expression; o, e [n]. Returns U [G], and the
    centred-rank matrix (ties get average ranks)."""
    from scipy.stats import rankdata
    R = rankdata(X, axis=1); R = R - R.mean(axis=1, keepdims=True)
    R = R / np.sqrt((R ** 2).sum(axis=1, keepdims=True))
    return R @ (o - e), R


def permutation_z(U, r):
    """Exact permutation mean and variance of U (each gene's centred, unit-norm ranks permuted
    across patients): E = 0, Var = sum (r_i - mean r)^2 / (n - 1). Returns z = U / sd and the
    two-sided normal p-value; compared with full permutation p-values in the checks."""
    from scipy.stats import norm
    sd = np.sqrt(((r - r.mean()) ** 2).sum() / (len(r) - 1))
    z = U / sd
    return z, 2 * norm.sf(np.abs(z))


def permutation_pvalues(U, R, r, B=10000, rng=None, chunk=2000):
    """Two-sided permutation p-values: permute patients (columns of R) jointly for all genes."""
    rng = rng or np.random.default_rng(100)
    exceed = np.zeros(len(U))
    for b0 in range(0, B, chunk):
        bb = min(chunk, B - b0)
        perms = np.stack([rng.permutation(len(r)) for _ in range(bb)])     # [bb, n]
        null = R @ r[perms].T                                              # [G, bb]
        exceed += (np.abs(null) >= np.abs(U)[:, None] - 1e-12).sum(1)
    return (exceed + 1) / (B + 1)


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(adj, 1); return out


def strat_moments(R, r, strata):
    """Exact mean and variance of U_g = sum_i R_gi r_i when r is permuted WITHIN strata
    (e.g. tumour stage): E = sum_s n_s Rbar_gs rbar_s,
    Var = sum_s SS(R_g in s) * SS(r in s) / (n_s - 1)."""
    mean = np.zeros(R.shape[0]); var = np.zeros(R.shape[0])
    for s in np.unique(strata):
        i = strata == s; ns = i.sum()
        if ns < 2:
            continue
        Rs, rs = R[:, i], r[i]
        mean += Rs.sum(1) * rs.mean()
        var += ((Rs - Rs.mean(1, keepdims=True)) ** 2).sum(1) * ((rs - rs.mean()) ** 2).sum() / (ns - 1)
    return mean, var


def strat_z(U, R, r, strata):
    from scipy.stats import norm
    m, v = strat_moments(R, r, strata)
    z = (U - m) / np.sqrt(np.maximum(v, 1e-300))
    return z, 2 * norm.sf(np.abs(z))


def strat_perm_pvalues(U, R, r, strata, B=100000, rng=None, chunk=5000):
    """Monte Carlo permutation p-values (within strata), two-sided around the permutation mean."""
    rng = rng or np.random.default_rng(100)
    m, _ = strat_moments(R, r, strata)
    idx = [np.where(strata == s)[0] for s in np.unique(strata)]
    exceed = np.zeros(len(U)); obs = np.abs(U - m)
    for b0 in range(0, B, chunk):
        bb = min(chunk, B - b0)
        perm = np.tile(np.arange(len(r)), (bb, 1))
        for ii in idx:
            perm[:, ii] = ii[np.argsort(rng.uniform(size=(bb, len(ii))), axis=1)]
        null = R @ r[perm].T
        exceed += (np.abs(null - m[:, None]) >= obs[:, None] - 1e-12).sum(1)
    return (exceed + 1) / (B + 1)
