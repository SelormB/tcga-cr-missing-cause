"""Machine-learning part, step 1: build train/test files for competing-risks random survival forests.

Prediction target: 5-year risk of cancer death, other-cause death as a competing event.
How unknown causes in the TRAINING data are handled (one model family per choice):
  EM_MI    proposed. M multiple imputations: for each, refit the stage-stratified EM on a bootstrap
           sample of the training patients, compute each unknown death's probability of being a cancer
           death, draw the cause. One forest per imputation; predictions averaged.
  CENSOR   unknown -> censored           DROP    unknown-cause patients removed
  CANCER   unknown -> cancer death       ORACLE  true causes (simulation only)
  CLIN_MI  clinical variables only (age, sex, stage), EM multiple imputation (does expression help?)
Genes: top --ntop by the stage-stratified rank-score screen, run INSIDE each training fold with that
variant's cause handling (no information from the test patients).
Evaluation causes for test patients: true causes (simulation); in TCGA, known causes plus M draws
for unknown causes from the EM fitted to all patients (metrics are averaged over the draws).
Data: --mode tcga (5-fold CV for each cancer type) or --mode sim (simulated, 70/30 splits).
"""
import argparse, importlib, os, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import npem

GRID = np.r_[np.arange(0, 10.01, 0.5), 40.0]
CODE = {"censored": 0, "cancer_death": 1, "other_death": 2, "cause_unknown": -1}


def screen_top(X, s, D, late, idx, ntop):
    """Stage-stratified rank score on patients idx with statuses s[idx]; returns top gene indices."""
    E, P, kend, hT = (x[idx] for x in D)
    g = late[idx]
    lam1, rho, o, _ = npem.em(s[idx], E, P, kend, hT, groups=g)
    r = o - (lam1[g] * E).sum(1)
    R = rankdata(X[:, idx], axis=1); R -= R.mean(1, keepdims=True)
    R /= np.sqrt((R ** 2).sum(1, keepdims=True))
    _, p = npem.strat_z(R @ r, R, r, g)
    return np.argsort(p)[:ntop]


def em_draws(s, D, late, idx, M, rng, boot=True):
    """M draws of the causes of unknown deaths among patients idx (EM refit on a bootstrap sample
    of idx when boot=True). Returns array [M, len(idx)] of statuses."""
    E, P, kend, hT = D
    out = np.tile(s[idx], (M, 1))
    unk = np.where(s[idx] == -1)[0]
    for m in range(M):
        b = rng.choice(idx, len(idx), replace=True) if boot else idx
        two = late[b].min() == 0 and late[b].max() == 1
        lam1, rho, _, _ = npem.em(s[b], E[b], P[b], kend[b], hT[b], groups=late[b] if two else None)
        ii = idx[unk]
        a = lam1[late[ii] if two else 0, kend[ii]]; c = rho[kend[ii]] * hT[ii]
        q = a / np.maximum(a + c, 1e-300)
        out[m, unk] = np.where(rng.uniform(size=len(unk)) < q, 1, 2)
    return out


def write_task(outdir, task, X, genes, T, age, male, late, s_obs, s_true, D, tr, te, M, ntop, rng, s_eval, cancer_idx=None):
    clin = pd.DataFrame({"age": age, "male": male, "late": late})
    variants = (["ORACLE"] if s_true is not None else []) + ["EM_MI", "CENSOR", "DROP", "CANCER", "CLIN_MI"]
    sel_rows = []
    for v in variants:
        if v == "ORACLE":
            st = {"status": s_true[tr]}; trv = tr; s_scr = s_true
        elif v in ("EM_MI", "CLIN_MI"):
            dr = em_draws(s_obs, D, late, tr, M, rng)
            st = {f"status_{m+1}": dr[m] for m in range(M)}; trv = tr; s_scr = s_obs
        elif v == "CENSOR":
            s2 = np.where(s_obs == -1, 0, s_obs); st = {"status": s2[tr]}; trv = tr; s_scr = s2
        elif v == "DROP":
            trv = tr[s_obs[tr] != -1]; st = {"status": s_obs[trv]}; s_scr = s_obs
        elif v == "CANCER":
            s2 = np.where(s_obs == -1, 1, s_obs); st = {"status": s2[tr]}; trv = tr; s_scr = s2
        if v == "CLIN_MI":
            top = np.array([], int)
        else:
            top = screen_top(X, s_scr, D, late, trv, ntop)
        if cancer_idx is not None and len(top):
            sel_rows.append((task, v, int(np.isin(top, cancer_idx).sum())))
        feat = clin.copy()
        for j in top:
            feat[f"g_{genes[j]}"] = X[j]
        train = pd.concat([pd.DataFrame({"time": T[trv], **st}), feat.iloc[trv].reset_index(drop=True)], axis=1)
        test = feat.iloc[te].reset_index(drop=True)
        train.to_csv(os.path.join(outdir, f"{task}__{v}__train.csv"), index=False)
        test.to_csv(os.path.join(outdir, f"{task}__{v}__test.csv"), index=False)
    ev = pd.DataFrame({"time": T[te]})
    for m in range(s_eval.shape[0]):
        ev[f"eval_{m+1}"] = s_eval[m]
    ev.to_csv(os.path.join(outdir, f"{task}__eval.csv"), index=False)
    return sel_rows


def safe(names):
    return np.array(["".join(ch if ch.isalnum() else "_" for ch in str(g)) for g in names])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tcga", "sim"], required=True)
    ap.add_argument("--types", default="LUSC,LUAD,HNSC")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5, help="repeated cross-validation (TCGA)")
    ap.add_argument("--outname", default="ml2")
    ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--ntop", type=int, default=50)
    ap.add_argument("--sim_reps", type=int, default=20)
    ap.add_argument("--sim_n", type=int, default=1000)
    a = ap.parse_args()
    OUT = os.environ.get("TCGA_OUT", ".")
    outdir = os.path.join(OUT, a.outname, a.mode); os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(100)
    sel = []
    if a.mode == "tcga":
        EX = os.path.join(OUT, "export")
        pt_all = pd.read_csv(os.path.join(EX, "patients.csv"))
        for ty in a.types.split(","):
            ex = pd.read_csv(os.path.join(EX, f"expr_{ty}.tsv.gz"), sep="\t", index_col=0)
            pt = pt_all[(pt_all.type == ty) & pt_all.barcode.isin(ex.columns)]
            pt = pt[pt.age.notna() & pt.sex.isin(["male", "female"]) & (pt.time_years > 0)].reset_index(drop=True)
            pt["dx_year"] = pt.dx_year.fillna(pt.dx_year.median())
            X = ex[pt.barcode].values.astype(float)
            ok = (~np.isnan(X).any(1)) & (np.median(X, 1) >= 1.0) & ((np.percentile(X, 75, 1) - np.percentile(X, 25, 1)) > 0)
            X = X[ok]; genes = safe(ex.index[ok].str.split("|").str[0])
            T = pt.time_years.values; age = pt.age.values.astype(float); sex = pt.sex.values
            late = (pt.stage.values == "late").astype(int)
            s = pt.status.map(CODE).values.astype(int)
            D = npem.design(T, age, sex, pt.dx_year.values.astype(float), GRID)
            ev_all = em_draws(s, D, late, np.arange(len(T)), a.M, rng, boot=False)   # evaluation causes
            for rp in range(a.repeats):
                fold = rng.permutation(len(T)) % a.folds
                for f in range(a.folds):
                    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
                    write_task(outdir, f"{ty}-r{rp+1}f{f+1}", X, genes, T, age, (sex == "male").astype(int), late, s, None,
                               D, tr, te, a.M, a.ntop, rng, ev_all[:, te])
                    print(f"{ty} repeat {rp+1} fold {f+1}: train {len(tr)}, test {len(te)}", flush=True)
    else:
        import jax
        S = importlib.import_module("05_sim_gpu")
        settings = {"mid_MAR": (-1.5, 0.0), "high_MAR": (-0.6, 0.0), "mid_MNAR2": (-1.5, float(np.log(2)))}
        sim = jax.jit(lambda k, am, ld: S.simulate_one(k, a.sim_n, S.P_GENES, am, ld, 1))
        for name, (am, ld) in settings.items():
            for r in range(a.sim_reps):
                obs, st, so, age, female, dxy, late, X = (np.asarray(x) for x in sim(jax.random.PRNGKey(5000 + r), am, ld))
                T = obs.astype(float); age = age.astype(float); sex = np.where(female == 1, "female", "male")
                D = npem.design(T, age, sex, dxy.astype(float), GRID)
                perm = rng.permutation(len(T)); ntr = int(0.7 * len(T))
                tr, te = np.sort(perm[:ntr]), np.sort(perm[ntr:])
                genes = np.array([f"{j}" for j in range(X.shape[0])])
                sel += write_task(outdir, f"{name}-r{r+1}", X.astype(float), genes, T, age, 1 - female, late.astype(int),
                                  so.astype(int), st.astype(int), D, tr, te, a.M, a.ntop, rng,
                                  st[te][None, :].astype(int), cancer_idx=np.arange(S.N_CANCER))
                print(f"{name} rep {r+1} written", flush=True)
        pd.DataFrame(sel, columns=["task", "variant", "cancer_genes_selected"]).to_csv(os.path.join(outdir, "selection.csv"), index=False)
    print("PREP DONE", flush=True)


if __name__ == "__main__":
    main()
