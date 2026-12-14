"""Figures 2 and 3 for the revised paper. Usage: python make_figures.py <outputs_dir> <paper_dir>"""
import sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, PAPER = sys.argv[1], sys.argv[2]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"       # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42,
})

def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)

# ---------------- Figure 2: validation ----------------
zb = pd.read_csv(f"{PAPER}/zero_by_year.csv").set_index("YEAR")
boot = json.load(open(f"{OUT}/bootstrap_result.json"))
splits = {k: pd.read_csv(f"{OUT}/events_{k}_v2.csv") for k in ("train", "val", "test")}

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"width_ratios": [1.35, 1, 1]})

# (a) zero-weight share by year, before vs after the flowering correction
ax = axes[0]
years = list(range(2011, 2022)); x = np.arange(len(years)); w = 0.38
before = [zb.loc[y, "before"] if y in zb.index else np.nan for y in years]
after = [zb.loc[y, "after"] if y in zb.index else np.nan for y in years]
ax.bar(x - w / 2 - 0.01, before, w, color=ORANGE, label="Naive treatment", linewidth=0)
ax.bar(x + w / 2 + 0.01, after, w, color=BLUE, label="This paper", linewidth=0)
ax.text(np.mean([years.index(2019), years.index(2020)]), 3, "no\nsurvey", ha="center", va="bottom", fontsize=6.5, color=INK2)
for y in (2018, 2021):
    i = years.index(y)
    ax.text(i - w / 2, before[i] + 1.5, f"{before[i]:.0f}%", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels([str(y)[2:] for y in years])
ax.set_xlabel("Survey year (20xx)"); ax.set_ylabel("Events with edge weight c = 0 (%)")
ax.set_ylim(0, 100); ygrid(ax)
ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1, bbox_to_anchor=(0.0, 1.0))
ax.set_title("(a) Zero-weight events by year")

# (b) bootstrap distribution of p-hat on the fine grid
ax = axes[1]
vals = np.array(boot["bootstrap_values"])
bins = np.arange(0.0975, 0.2526, 0.005)
ax.axvspan(boot["ci_95_low"], boot["ci_95_high"], color=BLUE, alpha=0.08, linewidth=0)
ax.hist(vals, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
ax.axvline(boot["point_estimate_p_hat_fine_grid"], color=INK, linewidth=1.2)
ax.axvline(boot["point_estimate_p_hat"], color=INK2, linewidth=1.0, linestyle=(0, (3, 2)))
top = ax.get_ylim()[1] * 1.45; ax.set_ylim(0, top)
ax.text(boot["point_estimate_p_hat_fine_grid"] + 0.003, top * 0.98, "fine grid\n$\\hat p$ = 0.17", va="top", fontsize=6.5)
ax.text(boot["point_estimate_p_hat"] - 0.003, top * 0.98, "pipeline\n$\\hat p$ = 0.15", va="top", ha="right", fontsize=6.5, color=INK2)
ax.text(boot["ci_95_high"] + 0.003, top * 0.55, f"95% CI\n{boot['ci_95_low']:.3f}–\n{boot['ci_95_high']:.3f}", ha="left", va="center", fontsize=6.5, color=INK2)
ax.set_xlim(0.095, 0.255); ax.set_xlabel("Bootstrap $\\hat p$ (B = 1,000)"); ax.set_ylabel("Resamples")
ygrid(ax); ax.set_title("(b) Detection probability")

# (c) ECDF of c by split (v2)
ax = axes[2]
for (k, d), col in zip(splits.items(), (BLUE, ORANGE, AQUA)):
    v = np.sort(d["c"].values); y = np.arange(1, len(v) + 1) / len(v)
    ax.step(v, y, where="post", color=col, linewidth=1.6, label=f"{k} (n = {len(v):,})")
ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02)
ax.set_xlabel("Edge weight c"); ax.set_ylabel("Cumulative share of events")
ygrid(ax); ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.03), handlelength=1.2)
ax.set_title("(c) Edge weight by split")

fig.tight_layout(w_pad=1.2)
fig.savefig(f"{PAPER}/figure2_validation.pdf", bbox_inches="tight")
fig.savefig(f"{PAPER}/figure2_validation.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 3: TGN application ----------------
res = pd.read_csv(f"{OUT}/tgn_results_summary.csv")
ap = res[res.metric == "AP"].set_index("test_negatives")
settings = [("random", "All events,\nrandom"), ("historical", "All events,\nhistorical"),
            ("random_transductive", "Seen species,\nrandom"), ("random_inductive", "New species,\nrandom")]
rank = json.load(open(f"{PAPER}/ranking.json"))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [2.6, 1]})
ax = axes[0]
x = np.arange(len(settings)); w = 0.26
methods = [("TGN_mean", "TGN (mean ± SD, 3 seeds)", BLUE), ("Popularity", "Popularity", ORANGE), ("EdgeBank", "EdgeBank", AQUA)]
for j, (col, lab, colr) in enumerate(methods):
    vals = [ap.loc[s, col] for s, _ in settings]
    err = [ap.loc[s, "TGN_sd"] for s, _ in settings] if col == "TGN_mean" else None
    ax.bar(x + (j - 1) * (w + 0.02), vals, w, color=colr, label=lab, linewidth=0,
           yerr=err, error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": INK})
    if col == "TGN_mean":
        for xi, v in zip(x, vals):
            ax.text(xi - (w + 0.02), v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in settings])
ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel("Average precision (test)"); ax.set_xlabel("Test events and type of negative")
ygrid(ax); ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), handlelength=1.0, columnspacing=1.2)
ax.set_title("(a) Link prediction", pad=16)

ax = axes[1]
metrics = [("hit@10", "Hit@10"), ("recall@10", "Recall@10")]
x = np.arange(2); w = 0.34
tg = [rank["tgn_mean"][m] for m, _ in metrics]; tg_sd = [rank["tgn_sd"][m] for m, _ in metrics]
po = [rank["popularity"][m] for m, _ in metrics]
ax.bar(x - w / 2 - 0.01, tg, w, color=BLUE, yerr=tg_sd, error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": INK}, linewidth=0)
ax.bar(x + w / 2 + 0.01, po, w, color=ORANGE, linewidth=0)
for xi, a, b in zip(x, tg, po):
    ax.text(xi - w / 2, a + 0.03, f"{a:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.text(xi + w / 2, b + 0.03, f"{b:.2f}", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in metrics]); ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel("Share (test plant-days)")
ygrid(ax); ax.set_title("(b) Top-10 ranking", pad=16)
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{PAPER}/figure3_tgn.pdf", bbox_inches="tight")
fig.savefig(f"{PAPER}/figure3_tgn.png", dpi=200, bbox_inches="tight")
print("figures written")
