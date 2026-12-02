"""Machine-learning part, step 3: evaluate 3- and 5-year cancer-death predictions on test patients.
  C-index for cancer death (Wolbers et al. competing-risks concordance, events up to the horizon)
  Brier score with inverse-probability-of-censoring weights (IPCW), and the index of prediction
  accuracy IPA = 1 - Brier / Brier(null), null = the test set's weighted cancer-death rate
  Calibration: observed/expected ratio (IPCW observed rate / mean predicted risk) and calibration
  slope (IPCW-weighted logistic regression of the outcome on logit predicted risk; 1 = ideal,
  < 1 = predictions too extreme)
TCGA: averaged over the M draws of unknown test causes. Usage: 09_ml_eval.py <sim|tcga> [outname]
Output: <outname>/<mode>/ml_results.csv, calibration_deciles.csv, ml_summary.txt."""
import glob, os, sys
import numpy as np
import pandas as pd

mode = sys.argv[1]; outname = sys.argv[2] if len(sys.argv) > 2 else "ml2"
D = os.path.join(os.environ.get("TCGA_OUT", "."), outname, mode)
HORIZONS = [3, 5]


def km_censor(T, s):
    o = np.argsort(T); Ts, cs = T[o], (s[o] == 0)
    times = np.unique(Ts[cs]); G = []; surv = 1.0
    for t in times:
        surv *= 1 - ((Ts == t) & cs).sum() / (Ts >= t).sum(); G.append(surv)
    times, G = np.array(times), np.array(G)

    def Gm(t):                                              # G(t-)
        t = np.atleast_1d(t); i = np.searchsorted(times, t, side="left") - 1
        return np.where(i >= 0, G[np.clip(i, 0, None)] if len(G) else 1.0, 1.0)
    return Gm


def weights(T, s, tau):
    Gm = km_censor(T, s)
    w = np.where((T <= tau) & (s != 0), 1 / np.maximum(Gm(T), 1e-6), 0.0)
    w = np.where(T > tau, 1 / max(float(Gm(tau)[0]), 1e-6), w)
    return w, ((T <= tau) & (s == 1)).astype(float)


def cindex(T, s, F, tau):
    num = den = 0.0
    for i in np.where((s == 1) & (T <= tau))[0]:
        comp = (T > T[i]) | ((T <= T[i]) & (s == 2)); comp[i] = False
        den += comp.sum(); num += (F[i] > F[comp]).sum() + 0.5 * (F[i] == F[comp]).sum()
    return num / den if den else np.nan


def cal_slope(w, y, F):
    x = np.log(np.clip(F, 1e-4, 1 - 1e-4) / (1 - np.clip(F, 1e-4, 1 - 1e-4)))
    Xd = np.c_[np.ones_like(x), x]; b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-Xd @ b))
        H = Xd.T @ (Xd * (w * p * (1 - p))[:, None]) + 1e-8 * np.eye(2)
        step = np.linalg.solve(H, Xd.T @ (w * (y - p))); b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b[1]


def metrics(T, s, F, tau):
    w, y = weights(T, s, tau)
    bs = np.mean(w * (y - F) ** 2); f0 = np.sum(w * y) / np.sum(w); bs0 = np.mean(w * (y - f0) ** 2)
    return dict(cindex=cindex(T, s, F, tau), brier=bs, ipa=1 - bs / bs0, oe=f0 / max(F.mean(), 1e-6),
                slope=cal_slope(w, y, F)), (w, y)


rows, cal = [], []
for pf in sorted(glob.glob(os.path.join(D, "*__pred.csv"))):
    task, var = os.path.basename(pf).split("__")[:2]
    pr = pd.read_csv(pf); ev = pd.read_csv(os.path.join(D, f"{task}__eval.csv"))
    for h in HORIZONS:
        F = pr[f"cif{h}"].values; res = []
        for c in [c for c in ev.columns if c.startswith("eval_")]:
            m, (w, y) = metrics(ev.time.values, ev[c].values.astype(int), F, h); res.append(m)
            cal.append(pd.DataFrame(dict(data=task.split("-")[0], variant=var, horizon=h, F=F, w=w, y=y,
                                         draw_weight=1.0 / sum(cc.startswith("eval_") for cc in ev.columns))))
        r = pd.DataFrame(res).mean().to_dict()
        rows.append(dict(task=task, data=task.split("-")[0], variant=var, horizon=h, **r))
R = pd.DataFrame(rows); R.to_csv(os.path.join(D, "ml_results.csv"), index=False)
C = pd.concat(cal, ignore_index=True)
C["decile"] = C.groupby(["data", "variant", "horizon"]).F.transform(lambda f: pd.qcut(f.rank(method="first"), 10, labels=False))
C["ww"] = C.w * C.draw_weight
dec = C.groupby(["data", "variant", "horizon", "decile"]).apply(
    lambda g: pd.Series(dict(predicted=np.average(g.F, weights=g.draw_weight), observed=np.sum(g.ww * g.y) / max(np.sum(g.ww), 1e-12)))).reset_index()
dec.to_csv(os.path.join(D, "calibration_deciles.csv"), index=False)

order = ["ORACLE", "EM_MI", "CENSOR", "DROP", "CANCER", "CLIN_MI"]
lines = [f"{R.task.nunique()} train/test splits; metrics are means over splits (standard error)"]
for h in HORIZONS:
    for met, lab in [("cindex", "C-index"), ("ipa", "IPA (>0 beats the average-risk prediction)"), ("brier", "Brier score"),
                     ("oe", "observed/expected (1 = calibrated)"), ("slope", "calibration slope (1 = ideal)")]:
        t = R[R.horizon == h].groupby(["data", "variant"])[met].agg(["mean", "sem"]).round(3)
        t = t["mean"].astype(str) + " (" + t["sem"].astype(str) + ")"
        t = t.unstack("variant")[[v for v in order if v in R.variant.unique()]]
        lines += [f"\n== {h}-year {lab}", t.to_string()]
sel = os.path.join(D, "selection.csv")
if os.path.exists(sel):
    s = pd.read_csv(sel); s["data"] = s.task.str.split("-").str[0]
    lines += ["\n== true cancer genes among the 50 selected (of 20)",
              s.groupby(["data", "variant"]).cancer_genes_selected.mean().round(2).unstack()[[v for v in order if v in s.variant.unique()]].to_string()]
txt = "\n".join(lines); print(txt); open(os.path.join(D, "ml_summary.txt"), "w").write(txt + "\n")
