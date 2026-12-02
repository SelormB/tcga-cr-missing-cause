"""Summarise the simulation study (output of 05_sim_gpu.py) into tables."""
import glob, os, sys
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("TCGA_OUT", "."), "sim")
M = ["ORACLE", "EM", "EM_DELTA", "CENSOR", "DROP", "CANCER"]
files = [f for f in glob.glob(os.path.join(D, "n*.csv"))]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
p = df.setting.str.extract(r"n(?P<n>\d+)_(?P<miss>\w+?)_(?P<mech>MAR|MNAR0\.5|MNAR2)_(?P<rho>rho\d)")
df = pd.concat([df, p], axis=1); df["n"] = df.n.astype(int)
rows = []
for (sid, n, mi, me, ro), g in df.groupby(["setting", "n", "miss", "mech", "rho"]):
    for m in M:
        err = g[f"{m}_cif"] - g.truth
        rows.append(dict(setting=sid, n=n, miss=mi, mech=me, rho=ro, method=m, reps=len(g),
                         unknown_share=g.unknown.sum() / g.deaths.sum(),
                         bias=err.mean(), rmse=np.sqrt((err ** 2).mean()),
                         coverage=((g[f"{m}_lo"] <= g.truth) & (g.truth <= g[f"{m}_hi"])).mean(),
                         ci_width=(g[f"{m}_hi"] - g[f"{m}_lo"]).mean(),
                         fdr=(g[f"{m}_false"] / g[f"{m}_disc"].clip(lower=1)).mean(),
                         power=(g[f"{m}_tp"] / 20).mean(), other_genes_found=g[f"{m}_otherfound"].mean()))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(D, "sim_summary.csv"), index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
out = []
def block(title, t):
    out.append("\n" + title); out.append(t.to_string())
order = {m: i for i, m in enumerate(M)}
key = ["bias", "rmse", "coverage", "fdr", "power", "other_genes_found"]
block(f"Settings run: {S.setting.nunique()} of 54; replicates per setting: {int(S.reps.median())}", pd.DataFrame())
for me in ["MAR", "MNAR0.5", "MNAR2"]:
    t = S[S.mech == me].groupby("method")[key].mean().sort_index(key=lambda s: s.map(order)).round(3)
    block(f"== {me}: averaged over n, missing share, rho", t)
t = S[(S.mech == "MAR")].pivot_table(index=["miss", "n"], columns="method", values="bias").round(3)[M]
block("== Bias of 5-year incidence by missing share and n (MAR)", t)
t = S[(S.mech == "MAR")].pivot_table(index=["miss", "n"], columns="method", values="coverage").round(3)[M]
block("== Coverage of 95% CI by missing share and n (MAR)", t)
t = S[(S.mech == "MAR")].pivot_table(index=["miss", "n"], columns="method", values="power").round(3)[M]
block("== Power of the gene screen (BH 10%) by missing share and n (MAR)", t)
t = S.pivot_table(index=["mech", "rho"], columns="method", values="fdr").round(3)[M]
block("== False discovery rate (target 0.10) by mechanism and other-cause excess", t)
txt = "\n".join(out); print(txt)
open(os.path.join(D, "sim_summary.txt"), "w").write(txt + "\n")
