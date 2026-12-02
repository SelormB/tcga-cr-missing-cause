"""Stage 2b: apply the nonparametric competing-risks EM to one TCGA cancer type.

For --type (e.g. LUSC):
  1. 5-year cancer-specific cumulative incidence, with the cause of death handled four ways
     (EM / unknown treated as censored / dropped / counted as cancer), bootstrap 95% CIs.
  2. Other-cause mortality relative to the US life table (rho), by period after diagnosis.
  3. Genome-wide screen: stage-stratified rank score statistic, exact within-stage permutation
     moments, Benjamini-Hochberg FDR; top genes confirmed with Monte Carlo permutations.
  4. Sensitivity to missing-not-at-random causes (delta = odds multiplier).
  5. 5-year cancer death risk by high vs low expression for the top genes (bootstrap CIs).
Inputs from R/02_export.R. Output: $TCGA_OUT/results/<TYPE>/.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import npem

CODE = {"censored": 0, "cancer_death": 1, "other_death": 2, "cause_unknown": -1}
VARIANTS = ["EM", "CENSOR", "DROP", "CANCER"]


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def variant_status(v, s):
    if v == "EM":
        return s, np.ones(len(s), bool)
    if v == "CENSOR":
        return np.where(s == -1, 0, s), np.ones(len(s), bool)
    if v == "DROP":
        return s, s != -1
    if v == "CANCER":
        return np.where(s == -1, 1, s), np.ones(len(s), bool)


def fit(s, D, idx, groups=None, delta=1.0):
    E, P, kend, hT = (x[idx] for x in D)
    g = None if groups is None else groups[idx]
    lam1, rho, o, _ = npem.em(s[idx], E, P, kend, hT, groups=g, delta=delta)
    return lam1, rho, o, E, P, g


def cif5(s, D, idx, grid, groups=None, delta=1.0):
    lam1, rho, o, E, P, g = fit(s, D, idx, groups, delta)
    return npem.cum_incidence(lam1, rho, E, P, grid, groups=g, t_eval=5.0), rho


def screen(X, s, D, strata, keep, delta=1.0):
    idx = np.where(keep)[0]
    lam1, rho, o, E, P, g = fit(s, D, idx, strata, delta)
    e = (lam1[g] * E).sum(1)                              # expected cancer events under the stage-specific fit
    r = o - e
    from scipy.stats import rankdata
    R = rankdata(X[:, idx], axis=1); R -= R.mean(1, keepdims=True)
    R /= np.sqrt((R ** 2).sum(1, keepdims=True))
    U = R @ r
    z, p = npem.strat_z(U, R, r, g)
    return U, z, p, npem.bh(p), R, r, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default="LUSC")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replicates for incidence CIs")
    ap.add_argument("--Bgene", type=int, default=300, help="bootstrap replicates for top-gene CIs")
    ap.add_argument("--Bperm", type=int, default=200000, help="Monte Carlo permutations for top genes")
    ap.add_argument("--ntop", type=int, default=100)
    ap.add_argument("--fdr", type=float, default=0.10)
    a = ap.parse_args()
    OUT = os.environ.get("TCGA_OUT", ".")
    EX = os.path.join(OUT, "export"); RES = os.path.join(OUT, "results", a.type); os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(100)
    rep = open(os.path.join(RES, "report.txt"), "w")

    def out(line=""):
        print(line, flush=True); rep.write(line + "\n")

    # ---------- data
    pt = pd.read_csv(os.path.join(EX, "patients.csv"))
    ex = pd.read_csv(os.path.join(EX, f"expr_{a.type}.tsv.gz"), sep="\t", index_col=0)
    pt = pt[(pt.type == a.type) & pt.barcode.isin(ex.columns)]
    pt = pt[pt.age.notna() & pt.sex.isin(["male", "female"]) & (pt.time_years > 0)].reset_index(drop=True)
    pt["dx_year"] = pt.dx_year.fillna(pt.dx_year.median())
    ex = ex[pt.barcode]
    X = ex.values.astype(float)
    ok = (~np.isnan(X).any(1)) & (np.median(X, 1) >= 1.0)
    ok &= (np.percentile(X, 75, axis=1) - np.percentile(X, 25, axis=1)) > 0
    X = X[ok]; genes = ex.index[ok].str.split("|").str[0].values
    gene_ids = ex.index[ok].values                         # SYMBOL|ENTREZ: unique (symbols repeat, e.g. "?")
    s = pt.status.map(CODE).values.astype(int)
    T = pt.time_years.values; age = pt.age.values.astype(float); sex = pt.sex.values; dxy = pt.dx_year.values.astype(float)
    st = pt.stage.fillna("unknown").astype(object).values
    if (st == "unknown").sum() < 10:
        st = np.where(st == "unknown", "early", st).astype(object)
    strata = pd.factorize(st, sort=True)[0]
    n = len(T)
    out(f"{a.type}: {n} patients, {X.shape[0]} expressed genes (of {len(ok)}); deaths {int((s != 0).sum())}: "
        f"cancer {int((s == 1).sum())}, other {int((s == 2).sum())}, unknown {int((s == -1).sum())}")
    out("stage strata: " + ", ".join(f"{k}={int((st == k).sum())}" for k in sorted(set(st))))
    out(f"median age {np.median(age):.0f}; median follow-up {np.median(T):.1f} years")

    grid = np.r_[np.arange(0, 10.01, 0.5), 40.0]
    D = npem.design(T, age, sex, dxy, grid)
    allidx = np.arange(n)

    # ---------- 1-2. incidence and other-cause mortality, with bootstrap CIs
    say("incidence + bootstrap")
    est = {}; boots = {v: [] for v in VARIANTS}
    for v in VARIANTS:
        sv, keep = variant_status(v, s)
        est[v] = cif5(sv, D, np.where(keep)[0], grid)[0][0]
    lam1, rho, o, _ = npem.em(s, *D)
    periods = [(0, 2), (2, 5), (5, 40)]

    def rho_period(rho_k, P):
        Pk = P.sum(0); return [float((rho_k * Pk)[(grid[:-1] >= lo) & (grid[:-1] < hi)].sum() /
                                     max(Pk[(grid[:-1] >= lo) & (grid[:-1] < hi)].sum(), 1e-12)) for lo, hi in periods]
    rho_hat = rho_period(rho, D[1]); rho_b = []
    unk = s == -1
    for b in range(a.B):
        bi = rng.integers(0, n, n)
        for v in VARIANTS:
            sv, keep = variant_status(v, s)
            ii = bi[keep[bi]]
            c, rr = cif5(sv, D, ii, grid)
            boots[v].append(c[0])
            if v == "EM":
                rho_b.append(rho_period(rr, D[1][ii]))
    rho_b = np.array(rho_b)
    out(f"\n1. Five-year cancer-specific cumulative incidence (95% bootstrap CI, B={a.B})")
    for v, lab in zip(VARIANTS, ["EM (proposed)", "unknown -> censored", "unknown dropped", "unknown -> cancer"]):
        lo, hi = np.percentile(boots[v], [2.5, 97.5])
        out(f"   {lab:22s} {est[v]:.3f}  ({lo:.3f}, {hi:.3f})")
    out(f"   EM: unknown-cause deaths attributed to cancer on average {o[unk].mean():.2f} "
        f"(range {o[unk].min():.2f}-{o[unk].max():.2f})" if unk.any() else "   no unknown causes")
    out("\n2. Other-cause mortality relative to the US general population (rho; 1 = same as people of the same age, sex, year)")
    for (lo, hi), r_, j in zip(periods, rho_hat, range(3)):
        l, h = np.percentile(rho_b[:, j], [2.5, 97.5])
        out(f"   years {lo}-{hi if hi < 40 else '+'}: {r_:.2f}  ({l:.2f}, {h:.2f})")
    exp_nat = D[1].sum(); obs_other = (s == 2).sum() + (1 - o[unk]).sum()
    out(f"   expected natural deaths from the life table {exp_nat:.1f}; estimated other-cause deaths {obs_other:.1f}")

    # ---------- 3. gene screen
    say("gene screen")
    res = {}
    for v in VARIANTS:
        sv, keep = variant_status(v, s)
        U, z, p, q, R, r, g = screen(X, sv, D, strata, keep)
        res[v] = (U, z, p, q)
        pd.DataFrame({"gene": genes, "gene_id": gene_ids, "U": U, "z": z, "p": p, "q_BH": q}).sort_values("p") \
          .to_csv(os.path.join(RES, f"genes_{v}.csv"), index=False)
        if v == "EM":
            R_em, r_em, g_em = R, r, g
    out(f"\n3. Genome-wide screen ({X.shape[0]} genes, stage-stratified rank score, BH FDR {a.fdr:.0%})")
    sel = {v: res[v][3] < a.fdr for v in VARIANTS}
    for v in VARIANTS:
        ov = (sel[v] & sel["EM"]).sum()
        out(f"   {v:7s} discoveries {int(sel[v].sum()):5d}   shared with EM {int(ov)}")
    top = np.argsort(res["EM"][2])[:a.ntop]
    say(f"Monte Carlo permutations for the top {a.ntop} genes (B={a.Bperm})")
    pp = npem.strat_perm_pvalues(res["EM"][0][top], R_em[top], r_em, g_em, B=a.Bperm, rng=np.random.default_rng(101))
    ratio = np.log10(pp) - np.log10(np.maximum(res["EM"][2][top], 1.0 / a.Bperm))
    out(f"   permutation check, top {a.ntop}: median log10(perm p / formula p) = {np.median(ratio):+.2f}, "
        f"max |.| {np.max(np.abs(ratio)):.2f} (formula p floored at 1/B)")
    tab = pd.DataFrame({"gene": genes[top], "z": res["EM"][1][top], "p_formula": res["EM"][2][top],
                        "p_permutation": pp, "q_BH": res["EM"][3][top],
                        "q_BH_censor": res["CENSOR"][3][top]})
    tab.to_csv(os.path.join(RES, "top_genes_EM.csv"), index=False)
    out("   top 15 genes (EM): z > 0 means higher expression -> more cancer deaths than expected")
    for _, rw in tab.head(15).iterrows():
        out(f"     {rw.gene:12s} z {rw.z:+6.2f}  p {rw.p_formula:.1e}  perm p {rw.p_permutation:.1e}  "
            f"q {rw.q_BH:.3f}  (q if unknown censored {rw.q_BH_censor:.3f})")

    # ---------- 4. MNAR sensitivity
    say("sensitivity")
    out("\n4. Sensitivity: unknown causes missing not at random (delta = odds multiplier that an\n"
        "   unknown-cause death was a cancer death; 1 = MAR)")
    rows = []
    for d in [0.25, 0.5, 1.0, 2.0, 4.0]:
        c = cif5(s, D, allidx, grid, delta=d)[0][0]
        _, _, p_, q_, *_ = screen(X, s, D, strata, np.ones(n, bool), delta=d)
        sd = q_ < a.fdr
        rows.append((d, c, int(sd.sum()), int((sd & sel["EM"]).sum()), len(set(np.argsort(p_)[:20]) & set(top[:20]))))
        out(f"   delta {d:4.2f}: 5y incidence {c:.3f}; discoveries {rows[-1][2]} (shared with MAR {rows[-1][3]}); "
            f"top-20 overlap {rows[-1][4]}/20")
    pd.DataFrame(rows, columns=["delta", "cif5", "discoveries", "shared_with_MAR", "top20_overlap"]) \
      .to_csv(os.path.join(RES, "sensitivity.csv"), index=False)

    # ---------- 5. top genes: 5-year risk by expression
    say("top-gene incidence")
    out("\n5. Five-year cancer death risk, high vs low expression (median split; 95% bootstrap CI).\n"
        "   These genes were chosen because they scored highest, so the differences are optimistic.")
    rows = []
    for j in top[:10]:
        grp = (X[j] > np.median(X[j])).astype(int)
        c = cif5(s, D, allidx, grid, groups=grp)[0]
        bb = []
        for b in range(a.Bgene):
            bi = rng.integers(0, n, n)
            if len(np.unique(grp[bi])) < 2:
                continue
            bb.append(np.diff(cif5(s, D, bi, grid, groups=grp)[0])[0])
        lo, hi = np.percentile(bb, [2.5, 97.5])
        rows.append((genes[j], c[0], c[1], c[1] - c[0], lo, hi))
        out(f"   {genes[j]:12s} low {c[0]:.3f}  high {c[1]:.3f}  difference {c[1]-c[0]:+.3f} ({lo:+.3f}, {hi:+.3f})")
    pd.DataFrame(rows, columns=["gene", "cif5_low", "cif5_high", "diff", "lo", "hi"]) \
      .to_csv(os.path.join(RES, "top_gene_cif.csv"), index=False)
    out("\nDONE " + a.type)
    rep.close()


if __name__ == "__main__":
    main()
