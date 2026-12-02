"""Paper figures, made on the cluster from the saved results. Each figure is written as PNG (300 dpi)
and PDF, with the plotted numbers as a CSV next to it (table view). Missing inputs are skipped.
  fig1_cif_curves      cancer-specific cumulative incidence, 0-5 years, four ways of handling unknown causes
  fig2_rho             other-cause mortality relative to the US life table, by period (bootstrap 95% CI)
  fig3_simulation      simulation study: bias, CI coverage, gene-screen power, false discovery rate
  fig4_luad_screen     LUAD gene screen: EM vs unknown-censored z statistics
  fig5_ml              random forests: IPA (simulation) and calibration observed/expected (TCGA)
  fig6_benchmark       seconds per simulation replicate: GPU, full CPU node, one core
Output: $TCGA_OUT/figures/."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import npem

OUT = os.environ.get("TCGA_OUT", "."); FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
TYPES = ["LUSC", "LUAD", "HNSC"]
# fixed colour + marker per method (colour never carries identity alone: markers and legends too)
STY = {"ORACLE":   dict(color="#191919", marker="s", ls="--", label="True causes (oracle)"),
       "EM":       dict(color="#257de0", marker="o", ls="-",  label="EM (proposed)"),
       "EM_MI":    dict(color="#257de0", marker="o", ls="-",  label="EM imputation (proposed)"),
       "CENSOR":   dict(color="#f47230", marker="v", ls="-",  label="Unknown → censored"),
       "DROP":     dict(color="#00b894", marker="D", ls="-",  label="Unknown dropped"),
       "CANCER":   dict(color="#f2a600", marker="^", ls="-",  label="Unknown → cancer"),
       "CLIN_MI":  dict(color="#ee7fac", marker="P", ls="-",  label="Clinical only (EM imputation)"),
       "EM_DELTA": dict(color="#6a4ce2", marker="X", ls=":",  label="EM, true δ")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "lines.markersize": 5, "legend.frameon": False})
CODE = {"censored": 0, "cancer_death": 1, "other_death": 2, "cause_unknown": -1}
GRID = np.r_[np.arange(0, 10.01, 0.5), 40.0]


def save(fig, name, table=None):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight"); plt.close(fig)
    if table is not None:
        table.to_csv(os.path.join(FIG, name + ".csv"), index=False)
    print("wrote", name, flush=True)


def load_type(ty):
    pt = pd.read_csv(os.path.join(OUT, "export", "patients.csv"))
    ex_cols = pd.read_csv(os.path.join(OUT, "export", f"expr_{ty}.tsv.gz"), sep="\t", nrows=0).columns[1:]
    pt = pt[(pt.type == ty) & pt.barcode.isin(ex_cols)]
    pt = pt[pt.age.notna() & pt.sex.isin(["male", "female"]) & (pt.time_years > 0)].reset_index(drop=True)
    pt["dx_year"] = pt.dx_year.fillna(pt.dx_year.median())
    s = pt.status.map(CODE).values.astype(int)
    D = npem.design(pt.time_years.values, pt.age.values.astype(float), pt.sex.values, pt.dx_year.values.astype(float), GRID)
    return s, D


def variant(v, s):
    if v == "CENSOR": return np.where(s == -1, 0, s), np.ones(len(s), bool)
    if v == "DROP": return s, s != -1
    if v == "CANCER": return np.where(s == -1, 1, s), np.ones(len(s), bool)
    return s, np.ones(len(s), bool)


def fig1_fig2():
    if not os.path.exists(os.path.join(OUT, "export", "patients.csv")):
        print("skip fig1/fig2: no export"); return
    times = np.arange(0.5, 5.01, 0.5)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True); rows = []
    periods = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 40)]; prow = []
    rng = np.random.default_rng(100)
    for ax, ty in zip(axs, TYPES):
        s, D = load_type(ty)
        for v in ["EM", "CENSOR", "DROP", "CANCER"]:
            sv, keep = variant(v, s); idx = np.where(keep)[0]
            lam1, rho, _, _ = npem.em(sv[idx], *(x[idx] for x in D))
            cif = [npem.cum_incidence(lam1, rho, D[0][idx], D[1][idx], GRID, t_eval=t)[0] for t in times]
            st = STY[v]; ax.plot(np.r_[0, times], np.r_[0, cif], color=st["color"], ls=st["ls"], marker=st["marker"],
                                 markevery=[len(times)], label=st["label"])
            rows += [dict(cancer=ty, method=v, years=t, cif=c) for t, c in zip(times, cif)]
        ax.set_title(ty, loc="left", fontweight="bold"); ax.set_xlabel("Years since diagnosis"); ax.set_xlim(0, 5.4)
        # rho by period with bootstrap CI
        def rho_p(idx):
            _, rho, _, _ = npem.em(s[idx], *(x[idx] for x in D)); Pk = D[1][idx].sum(0)
            return [float((rho * Pk)[(GRID[:-1] >= lo) & (GRID[:-1] < hi)].sum() / max(Pk[(GRID[:-1] >= lo) & (GRID[:-1] < hi)].sum(), 1e-12)) for lo, hi in periods]
        est = rho_p(np.arange(len(s)))
        bt = np.array([rho_p(rng.integers(0, len(s), len(s))) for _ in range(500)])
        for (lo, hi), e, j in zip(periods, est, range(len(periods))):
            l, h = np.percentile(bt[:, j], [2.5, 97.5])
            prow.append(dict(cancer=ty, period=f"{lo}-{hi if hi < 40 else ''}".rstrip("-") + ("+" if hi == 40 else ""), rho=e, lo=l, hi=h))
    axs[0].set_ylabel("Cumulative incidence of cancer death")
    axs[-1].legend(loc="lower right", fontsize=8)
    save(fig, "fig1_cif_curves", pd.DataFrame(rows))
    P = pd.DataFrame(prow)
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    mk = {"LUSC": ("o", "#257de0"), "LUAD": ("s", "#f47230"), "HNSC": ("^", "#00b894")}
    labs = P.period.unique(); x = np.arange(len(labs))
    for j, ty in enumerate(TYPES):
        d = P[P.cancer == ty].set_index("period").loc[labs]
        ax.errorbar(x + (j - 1) * 0.18, d.rho, yerr=[d.rho - d.lo, d.hi - d.rho], fmt=mk[ty][0], color=mk[ty][1],
                    capsize=2, lw=1.2, label=ty)
    ax.axhline(1, color="#666666", lw=1, ls="--", label="US population (ρ = 1)")
    ax.set_xticks(x); ax.set_xticklabels([f"{l} yr" for l in labs]); ax.set_xlabel("Period after diagnosis")
    ax.set_ylabel("Other-cause mortality ÷ life table (ρ)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    save(fig, "fig2_rho", P)


def fig3():
    f = os.path.join(OUT, "sim", "sim_summary.csv")
    if not os.path.exists(f):
        print("skip fig3"); return
    S = pd.read_csv(f); mar = S[S.mech == "MAR"]
    M = ["ORACLE", "EM", "CENSOR", "DROP", "CANCER"]; mo = ["low", "mid", "high"]; xl = ["~10%", "~25%", "~40%"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.4)); axs = axs.ravel()
    for m in M:
        st = STY[m]
        b = mar[mar.method == m].groupby("miss").bias.mean().reindex(mo)
        c = mar[(mar.method == m) & (mar.n == 1000)].groupby("miss").coverage.mean().reindex(mo)
        p = mar[(mar.method == m) & (mar.miss == "high")].groupby("n").power.mean()
        for ax, y, xs in [(axs[0], b.values, range(3)), (axs[1], c.values, range(3)), (axs[2], p.values, range(len(p)))]:
            ax.plot(list(xs), y, color=st["color"], ls=st["ls"], marker=st["marker"], label=st["label"])
    axs[0].axhline(0, color="#666666", lw=1); axs[0].set_title("A. Bias, 5-year incidence", loc="left")
    axs[1].axhline(0.95, color="#666666", lw=1, ls=":"); axs[1].set_ylim(-0.03, 1.03); axs[1].text(2.05, 0.95, "0.95", va="center", fontsize=8, color="#666666"); axs[1].set_title("B. 95% CI coverage (n = 1,000)", loc="left")
    axs[2].set_title("C. Gene-screen power (~40% unknown)", loc="left")
    for ax in axs[:2]:
        ax.set_xticks(range(3)); ax.set_xticklabels(xl); ax.set_xlabel("Deaths with unknown cause")
    ns = sorted(mar.n.unique()); axs[2].set_xticks(range(len(ns))); axs[2].set_xticklabels(ns); axs[2].set_xlabel("Patients (n)")
    fd = S.groupby(["mech", "method"]).fdr.mean().unstack()
    mech = ["MAR", "MNAR0.5", "MNAR2"]
    for j, m in enumerate(M):
        st = STY[m]; axs[3].plot(np.arange(3) + (j - 2) * 0.08, fd.loc[mech, m], st["marker"], color=st["color"], ls="none")
    axs[3].axhline(0.10, color="#666666", lw=1, ls="--"); axs[3].set_ylim(0, 0.15)
    axs[3].set_xticks(range(3)); axs[3].set_xticklabels(["MAR", "MNAR δ=0.5", "MNAR δ=2"]); axs[3].set_title("D. False discovery rate (target 0.10)", loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.01, 0.99, "Panels A-C: causes missing at random", fontsize=8, color="#666666", va="top")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, "fig3_simulation", S)


def fig4():
    fe, fc = (os.path.join(OUT, "results", "LUAD", f"genes_{v}.csv") for v in ["EM", "CENSOR"])
    if not (os.path.exists(fe) and os.path.exists(fc)):
        print("skip fig4"); return
    e = pd.read_csv(fe); c = pd.read_csv(fc)
    key = "gene_id" if "gene_id" in e.columns else "gene"
    if key == "gene":                                       # older files: symbols repeat ("?"), drop them
        bad = set(e.gene[e.gene.duplicated(keep=False)]) | set(c.gene[c.gene.duplicated(keep=False)])
        e = e[~e.gene.isin(bad)]; c = c[~c.gene.isin(bad)]
        print(f"fig4: no gene_id column; dropped genes with repeated symbols {sorted(bad)[:5]}...")
    d = e.merge(c.drop(columns=["gene"]) if key == "gene_id" else c, on=key, suffixes=("_em", "_cen"))
    assert len(d) == len(e), "gene merge changed the number of genes"
    d["group"] = np.select([(d.q_BH_em < .1) & (d.q_BH_cen < .1), d.q_BH_em < .1, d.q_BH_cen < .1],
                           ["Both", "EM only", "Censored only"], "Neither")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    sty = {"Neither": ("#c8c8c8", ".", 3), "Both": ("#257de0", "o", 7), "EM only": ("#00b894", "D", 7), "Censored only": ("#f47230", "v", 9)}
    for g in ["Neither", "Both", "EM only", "Censored only"]:
        x = d[d.group == g]; col, mk, sz = sty[g]
        ax.scatter(x.z_cen, x.z_em, s=sz, c=col, marker=mk, lw=0, label=f"{g} ({len(x)})")
    lim = np.ceil(np.abs(d[["z_em", "z_cen"]]).max().max()); ax.plot([-lim, lim], [-lim, lim], color="#666666", lw=1, ls="--")
    ax.set_xlabel("z, unknown causes censored"); ax.set_ylabel("z, EM (proposed)")
    ax.set_title(f"LUAD: {len(d):,} genes, discoveries at FDR 10%", loc="left"); ax.legend(loc="upper left", fontsize=7, markerscale=1.5)
    save(fig, "fig4_luad_screen", d[["gene", "z_em", "z_cen", "q_BH_em", "q_BH_cen", "group"]])


def fig5():
    fs, ft = (os.path.join(OUT, "ml2", m, "ml_results.csv") for m in ["sim", "tcga"])
    if not (os.path.exists(fs) and os.path.exists(ft)):
        print("skip fig5"); return
    S = pd.read_csv(fs); T = pd.read_csv(ft)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, D_, met, h, groups, title, ref in [
            (axs[0], S, "ipa", 5, ["mid_MAR", "high_MAR", "mid_MNAR2"], "Simulation: 5-year IPA (higher is better)", 0),
            (axs[1], T, "oe", 3, TYPES, "TCGA: 3-year observed / expected risk", 1)]:
        vs = [v for v in ["ORACLE", "EM_MI", "CENSOR", "DROP", "CANCER", "CLIN_MI"] if v in D_.variant.unique()]
        for j, v in enumerate(vs):
            g = D_[(D_.horizon == h) & (D_.variant == v)].groupby("data")[met].agg(["mean", "sem"]).reindex(groups)
            st = STY[v]
            ax.errorbar(np.arange(len(groups)) + (j - len(vs) / 2) * 0.1, g["mean"], yerr=1.96 * g["sem"], fmt=st["marker"],
                        color=st["color"], capsize=2, lw=1.2, label=st["label"])
        ax.axhline(ref, color="#666666", lw=1, ls="--"); ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g.replace("_", " ") for g in groups]); ax.set_title(title, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig5_ml", pd.concat([S.assign(source="sim"), T.assign(source="tcga")]))


def fig6():
    f = os.path.join(OUT, "bench", "bench_summary_fair.csv")
    if not os.path.exists(f):
        print("skip fig6"); return
    B = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for col, lab, c, mk in [("cpu1", "1 CPU core", "#f47230", "v"), ("cpu64par", "Full 64-core node", "#00b894", "D"),
                            ("gpu", "A100 GPU slice", "#257de0", "o")]:
        ax.plot(B.n, B[col], color=c, marker=mk, label=lab)
        ax.annotate(f"{B[col].iloc[-1]:.3g}s", (B.n.iloc[-1], B[col].iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#191919", va="center")
    ax.set_yscale("log"); ax.set_xlabel("Patients per replicate (n)"); ax.set_ylabel("Seconds per replicate (log scale)")
    ax.set_xticks(B.n); ax.legend(loc="upper left", bbox_to_anchor=(1.12, 1.0)); ax.set_title("Simulation cost per replicate", loc="left")
    save(fig, "fig6_benchmark", B)


if __name__ == "__main__":
    for fn in [fig1_fig2, fig3, fig4, fig5, fig6]:
        try:
            fn()
        except Exception as ex:                              # one failed figure should not stop the rest
            print(f"FAILED {fn.__name__}: {ex!r}", flush=True)
    print("FIGURES DONE", flush=True)
