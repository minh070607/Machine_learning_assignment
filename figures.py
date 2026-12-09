"""Generate the poster figures."""
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.metrics import roc_curve

OUT = "out"
FIG = "figs"
import os
os.makedirs(FIG, exist_ok=True)
R = json.load(open(f"{OUT}/numbers.json"))
grid = pd.read_csv(f"{OUT}/grid_results.csv")

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, AXIS, GRID, GREY = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#9c9c9c"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 11,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.facecolor": "white", "text.color": INK,
})


def save(fig, name):
    fig.savefig(f"{FIG}/{name}")
    plt.close(fig)


# Fig 1 - methodology flow (graphviz)
dot = r'''
digraph G {
  graph [rankdir=TB, nodesep=0.35, ranksep=0.32, fontname="Liberation Sans", bgcolor="white", dpi=300, pad=0.15];
  node  [shape=box, style="rounded,filled", fillcolor="white", color="#9c9c9c", penwidth=1.2,
         fontname="Liberation Sans", fontsize=12, fontcolor="#191919", margin="0.16,0.08"];
  edge  [color="#666666", penwidth=1.2, arrowsize=0.7, fontname="Liberation Sans", fontsize=10.5, fontcolor="#666666"];

  raw   [label=<<b>1  Understand</b><br/>456 city blocks × 12 variables<br/>failure: 168 (36.8%) vs 288 (63.2%)>];
  clean [label=<<b>2  Rule-based cleaning (whole file)</b><br/>2 typos fixed · 2 impossible values → missing>];
  split [label=<<b>3  Stratified 80 / 20 split</b> (seed 42)>];
  train [label=<<b>Training set</b><br/>364 blocks<br/>230 no failure · 134 failure>, fillcolor="#e8f1fc", color="#257de0"];
  test  [label=<<b>Test set — locked away</b><br/>92 blocks<br/>58 no failure · 34 failure>, fillcolor="#fdeee6", color="#f47230"];
  screen[label=<<b>4  Screen variables</b> (training only)<br/>χ² tests, correlations → 8 numeric + season>];
  cv    [label=<<b>5–6  Validate &amp; tune</b><br/>10-fold stratified CV × 3 repeats<br/>each fold: ≈328 train / ≈36 validate<br/>imputation · scaling · one-hot fitted inside each fold<br/>76 settings: 12 LR · 28 tree · 36 NN<br/>metric: mean CV ROC-AUC (+ F1, recall)>, fillcolor="#e8f1fc", color="#257de0"];
  pick  [label=<<b>7  Select &amp; refit</b><br/>best = L1 logistic regression, C = 1<br/>retrained on all 364 training blocks>, fillcolor="#e8f1fc", color="#257de0"];
  eval  [label=<<b>8  Test once &amp; interpret</b><br/>confusion matrix · AUC · recall · precision<br/>F1 · MCC · bootstrap 95% CI · errors by group>, fillcolor="#fdeee6", color="#f47230"];

  raw -> clean -> split;
  split -> train [label=" 80%"];
  split -> test  [label=" 20%"];
  train -> screen -> cv -> pick -> eval;
  test -> eval [style=dashed, label=" used once"];
  {rank=same; train; test;}
}
'''
open(f"{FIG}/fig1.dot", "w", encoding="utf-8").write(dot)
subprocess.run(["dot", "-Tpng", f"{FIG}/fig1.dot", "-o", f"{FIG}/Fig1_methodology_flow.png"], check=True)

# Fig 2 - histogram error example
HERE = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(HERE, "urbandata.csv")
raw = pd.read_csv(RAW_CSV)
mf = raw.material_flexibility
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.55, 1]})
bins = np.arange(24, 93, 1)
n, b, patches = a1.hist(mf, bins=bins, color=GREY, edgecolor="white", linewidth=0.6)
for p, left in zip(patches, b[:-1]):
    if left >= 60:
        p.set_facecolor(ORANGE)
a1.set_title("A  Raw data (n = 456): an isolated bar", fontsize=11.5)
a1.set_xlabel("material_flexibility")
a1.set_ylabel("Number of city blocks")
a1.annotate("2 blocks = 91.16\nnext highest = 40.45\n→ recording error", xy=(90.6, 7.5), xytext=(60, 34),
            fontsize=10.5, color=INK, ha="left",
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
a1.plot([91.66], [5.5], marker="v", color=ORANGE, ms=5.5)
a1.set_xlim(23, 95)
a1.set_xticks([30, 40, 50, 60, 70, 80, 90])
clean_mf = mf[mf <= 60]
a2.hist(clean_mf, bins=np.arange(24, 42, 1), color=BLUE, edgecolor="white", linewidth=0.6)
a2.set_title("B  After cleaning: 454 valid values", fontsize=11.5)
a2.set_xlabel("material_flexibility")
a2.axvline(R["train_medians"]["material_flexibility"], color=ORANGE, lw=1.4)
a2.text(34.0, 86, f"orange line = training\nmedian {R['train_medians']['material_flexibility']:.2f}, used to\nimpute the 2 errors\n(set to missing first)",
        fontsize=9.5, color=INK, va="top", ha="left")
for ax in (a1, a2):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
fig.tight_layout(w_pad=1.5)
save(fig, "Fig2_histogram_material_flexibility.png")

# Fig 3 - all 76 validation AUCs
cmap = LinearSegmentedColormap.from_list("blue", RAMP)
VMIN, VMAX = 0.85, 0.97


def heat(ax, M, rows, cols, title, xlabel, ylabel, best_rc):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if v < VMIN:
                fc, tc = "#efefef", INK2
            else:
                fc = cmap((v - VMIN) / (VMAX - VMIN))
                tc = "white" if v > 0.935 else INK
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fc, edgecolor="white", lw=1.5))
            ax.text(j + 0.5, i + 0.5, f"{v:.3f}", ha="center", va="center", fontsize=9.2, color=tc,
                    fontweight="bold" if (i, j) == best_rc else "normal")
    bi, bj = best_rc
    ax.add_patch(Rectangle((bj + 0.04, bi + 0.04), 0.92, 0.92, fill=False, edgecolor=ORANGE, lw=2.6))
    ax.set_xlim(0, M.shape[1]); ax.set_ylim(M.shape[0], 0)
    ax.set_xticks(np.arange(M.shape[1]) + 0.5); ax.set_xticklabels(cols, fontsize=9.5)
    ax.set_yticks(np.arange(M.shape[0]) + 0.5); ax.set_yticklabels(rows, fontsize=9.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=11.5)
    ax.set_xlabel(xlabel, fontsize=10); ax.set_ylabel(ylabel, fontsize=10)


lrg = grid[grid.model == "Logistic Regression"]
Cs = [0.001, 0.01, 0.1, 1, 10, 100]
M_lr = np.array([[lrg[(lrg.p_penalty == p) & (lrg.p_C == c)].cv_auc_mean.item() for c in Cs] for p in ["L1", "L2"]])
dtg = grid[grid.model == "Decision Tree"]
depths = ["2", "3", "4", "5", "6", "8", "none"]
leaves = [1, 5, 10, 20]
M_dt = np.array([[dtg[(dtg.p_max_depth.astype(str) == d) & (dtg.p_min_samples_leaf == l)].cv_auc_mean.item()
                  for l in leaves] for d in depths])
nng = grid[grid.model == "Neural Network"]
hs = ["3", "5", "10", "20", "50", "10-10"]
alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10]
M_nn = np.array([[nng[(nng.p_hidden.astype(str) == h) & (np.isclose(nng.p_alpha, a))].cv_auc_mean.item()
                  for a in alphas] for h in hs])

fig = plt.figure(figsize=(11.6, 4.3))
gs = fig.add_gridspec(2, 3, width_ratios=[6, 4, 6], height_ratios=[2, 5], wspace=0.5, hspace=0.95)
ax_lr = fig.add_subplot(gs[0, 0])
heat(ax_lr, M_lr, ["L1", "L2"], ["0.001", "0.01", "0.1", "1", "10", "100"],
     "Logistic regression (12)", "C  (inverse regularisation strength)", "penalty", (0, 3))
ax_note = fig.add_subplot(gs[1, 0]); ax_note.axis("off")
ax_note.text(0, 0.98, "Each cell = mean validation ROC-AUC\nover 30 folds (10-fold stratified CV × 3)\non the 364 training blocks.",
             fontsize=9.6, color=INK2, va="top", linespacing=1.4)
ax_note.add_patch(Rectangle((0.0, 0.50), 0.07, 0.13, fill=False, edgecolor=ORANGE, lw=2.4, transform=ax_note.transAxes, clip_on=False))
ax_note.text(0.10, 0.565, "best setting of each model family", fontsize=9.6, color=INK2, va="center", transform=ax_note.transAxes)
ax_note.add_patch(Rectangle((0.0, 0.30), 0.07, 0.13, facecolor="#efefef", edgecolor="none", transform=ax_note.transAxes, clip_on=False))
ax_note.text(0.10, 0.365, "AUC 0.500: every weight shrunk to zero", fontsize=9.6, color=INK2, va="center", transform=ax_note.transAxes)
heat(fig.add_subplot(gs[:, 1]), M_dt, depths, [str(l) for l in leaves],
     "Decision tree (28)", "min_samples_leaf", "max_depth", (3, 2))
heat(fig.add_subplot(gs[:, 2]), M_nn, ["3", "5", "10", "20", "50", "10+10"],
     ["1e-4", "1e-3", "0.01", "0.1", "1", "10"],
     "Neural network, ReLU (36)", "α  (L2 weight decay)", "hidden units per layer", (5, 5))
pos = ax_note.get_position()
cax = fig.add_axes([pos.x0, pos.y0 + 0.02, pos.width * 0.62, 0.028])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(VMIN, VMAX))
cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
cb.set_ticks([0.85, 0.88, 0.91, 0.94, 0.97]); cb.ax.tick_params(labelsize=9, length=0)
cb.outline.set_visible(False)
cax.set_title("colour scale: validation ROC-AUC", fontsize=9.3, color=INK2, loc="left", fontweight="normal")
save(fig, "Fig3_hyperparameter_grid_AUC.png")

# Fig 4 - confusion matrix (test)
t = R["test"]
cells = [[("TN", t["TN"], "correctly cleared", True), ("FP", t["FP"], "false alarm", False)],
         [("FN", t["FN"], "missed failure", False), ("TP", t["TP"], "failure caught", True)]]
rowtot = [t["TN"] + t["FP"], t["FN"] + t["TP"]]
fig, ax = plt.subplots(figsize=(4.9, 4.1))
for i in range(2):
    for j in range(2):
        code, n, lab, ok = cells[i][j]
        ax.add_patch(FancyBboxPatch((j + 0.04, i + 0.04), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=BLUE if ok else ORANGE, alpha=0.16 if ok else 0.2,
                                    edgecolor=BLUE if ok else ORANGE, lw=1.6))
        ax.text(j + 0.5, i + 0.42, f"{n}", ha="center", va="center", fontsize=30, fontweight="bold", color=INK)
        ax.text(j + 0.5, i + 0.68, f"{code} · {lab}", ha="center", va="center", fontsize=10.5, color=INK)
        ax.text(j + 0.5, i + 0.82, f"{100 * n / rowtot[i]:.1f}% of row", ha="center", va="center", fontsize=9.5, color=INK2)
ax.set_xlim(0, 2); ax.set_ylim(2, 0)
ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["No failure", "Failure"], fontsize=11)
ax.set_yticks([0.5, 1.5]); ax.set_yticklabels([f"No failure\n(n = {rowtot[0]})", f"Failure\n(n = {rowtot[1]})"], fontsize=11)
ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
ax.set_xlabel("Predicted", fontsize=11, labelpad=8); ax.set_ylabel("Actual", fontsize=11)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.text(0.02, -0.02, f"Test set, 92 unseen blocks, threshold 0.5 · accuracy {100*t['acc']:.1f}% · "
         f"recall {100*t['recall']:.1f}% · precision {100*t['precision']:.1f}%", fontsize=9.5, color=INK2)
save(fig, "Fig4_confusion_matrix_test.png")

# Fig 5 - ROC (optional)
p_test, oof = np.load(f"{OUT}/p_test.npy"), np.load(f"{OUT}/oof.npy")
y_test, y_train = np.load(f"{OUT}/y_test.npy"), np.load(f"{OUT}/y_train.npy")
fig, ax = plt.subplots(figsize=(4.6, 4.0))
fv, tv, _ = roc_curve(y_train, oof)
ft, tt, _ = roc_curve(y_test, p_test)
ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
ax.plot(fv, tv, color=GREY, lw=2, label=f"Validation, out-of-fold (n = 364): AUC {R['oof_auc']:.3f}")
ax.plot(ft, tt, color=BLUE, lw=2, label=f"Test (n = 92): AUC {R['test']['auc']:.3f}")
ax.plot(R["test"]["FP"] / 58, R["test"]["TP"] / 34, "o", color=ORANGE, ms=8, zorder=5)
ax.annotate("threshold 0.5:\n31/34 caught, 1/58 false alarm", xy=(1 / 58, 31 / 34), xytext=(0.18, 0.62),
            fontsize=9.5, arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
ax.set_xlabel("False-alarm rate (1 − specificity)"); ax.set_ylabel("Failures caught (recall)")
ax.set_xlim(-0.01, 1); ax.set_ylim(0, 1.01)
ax.legend(loc="lower right", fontsize=9, frameon=False)
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
save(fig, "Fig5_ROC_curve.png")

# Fig 6 - odds ratios of final LR
sd = R["scaler_sd_train"]
OR = R["odds_ratio"]
rows = [("season = summer (vs autumn)", OR["season=summer"]),
        (f"surface_debris (+1 SD = {sd['surface_debris']:.2f})", OR["surface_debris"]),
        (f"asset_density (+1 SD = {sd['asset_density']:.2f})", OR["asset_density"]),
        (f"infrastructure_age (+1 SD = {sd['infrastructure_age']:.1f})", OR["infrastructure_age"]),
        ("material_flexibility", None), ("structural_mass_ratio", None), ("recent_precipitation", None),
        ("vibration_exposure", None), ("moisture_stress", None),
        ("season = spring (vs autumn)", OR["season=spring"]),
        ("season = winter (vs autumn)", OR["season=winter"])]
fig, ax = plt.subplots(figsize=(7.0, 4.3))
for i, (lab, v) in enumerate(rows):
    if v is None:
        ax.plot(1, i, "o", color=GREY, ms=6)
        ax.text(1.12, i, "weight = 0 (removed by L1)", va="center", fontsize=9.5, color=INK2)
    else:
        c = ORANGE if v > 1 else BLUE
        ax.plot([1, v], [i, i], color=c, lw=7, solid_capstyle="butt")
        ax.text(v * (1.12 if v > 1 else 0.89), i, f"× {v:.2f}", va="center", ha="left" if v > 1 else "right",
                fontsize=10.5, color=INK, fontweight="bold")
ax.axvline(1, color=INK2, lw=1)
ax.set_xscale("log"); ax.set_xlim(0.05, 20)
ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "8"])
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=10)
ax.set_ylim(len(rows) - 0.4, -0.6)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Odds ratio of failure (log scale)   ← lowers risk  |  raises risk →")
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
save(fig, "Fig6_odds_ratios_final_model.png")

# Fig 7 - errors by season (validation predictions)
g = R["group_oof_season"]
order = ["summer", "autumn", "spring", "winter"]
fig, ax = plt.subplots(figsize=(7.0, 3.5))
x = np.arange(len(order)); w = 0.36
rec = [100 * g[s]["TP"] / (g[s]["TP"] + g[s]["FN"]) for s in order]
fpr = [100 * g[s]["FP"] / (g[s]["FP"] + g[s]["TN"]) for s in order]
b1 = ax.bar(x - w / 2, rec, w, color=BLUE, label="Failures caught (recall)")
b2 = ax.bar(x + w / 2, fpr, w, color=ORANGE, label="Safe blocks flagged (false-alarm rate)")
for i, s in enumerate(order):
    ax.text(x[i] - w / 2, rec[i] + 2, f"{rec[i]:.0f}%\n({g[s]['TP']}/{g[s]['TP'] + g[s]['FN']})", ha="center",
            va="bottom", fontsize=9.5)
    ax.text(x[i] + w / 2, fpr[i] + 2, f"{fpr[i]:.0f}%\n({g[s]['FP']}/{g[s]['FP'] + g[s]['TN']})", ha="center",
            va="bottom", fontsize=9.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{s.capitalize()}\n{100 * g[s]['failures'] / g[s]['n']:.0f}% fail, n = {g[s]['n']}"
                    for s in order], fontsize=10)
ax.set_ylim(0, 125); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("% of blocks")
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=9.5, frameon=False, ncol=2, bbox_to_anchor=(1, 1.04))
ax.tick_params(axis="x", length=0)
save(fig, "Fig7_errors_by_season.png")

# Fig 8 - readable decision tree (depth 3)
exec(open("analysis.py", encoding="utf-8").read().split("GRID = []")[0])
from sklearn.tree import plot_tree
tp_ = Pipeline([("prep", preprocessor(["inspection_season"], False)), ("model", tree(3, 10))]).fit(Xtr, ytr)
names = NUM + [f"season={v}" for v in tp_.named_steps["prep"].named_transformers_["cat"].categories_[0]]
m = tp_.named_steps["model"]
fig, ax = plt.subplots(figsize=(12, 5.2))
arts = plot_tree(m, feature_names=names, class_names=["No failure", "Failure"], filled=True, impurity=False,
                 rounded=True, fontsize=10, ax=ax, precision=2)
node_arts = [a for a in arts if a.get_bbox_patch() is not None]
assert len(node_arts) == m.tree_.node_count, (len(node_arts), m.tree_.node_count)
import re
def relabel(txt):
    out = []
    for line in txt.split("\n"):
        mm = re.match(r"season=(\w+) <= 0.5", line)
        if mm:
            out.append(f"season is not {mm.group(1)}?")
            continue
        mm = re.match(r"(\w+) <= ([\d.]+)", line)
        if mm:
            out.append(f"{mm.group(1)} ≤ {mm.group(2)}?")
            continue
        mm = re.match(r"samples = (\d+)", line)
        if mm:
            out.append(f"{mm.group(1)} blocks")
            continue
        mm = re.match(r"value = \[([\d.]+), ([\d.]+)\]", line)
        if mm:
            out.append(f"{int(float(mm.group(1)))} no fail · {int(float(mm.group(2)))} fail")
            continue
        mm = re.match(r"class = (.+)", line)
        if mm:
            out.append(f"→ {mm.group(1)}")
            continue
        out.append(line)
    return "\n".join(out)
for a, node in zip(node_arts, range(m.tree_.node_count)):
    v = m.tree_.value[node][0]
    frac = v[1] / v.sum()
    col = np.array(matplotlib.colors.to_rgb(ORANGE if frac >= 0.5 else BLUE))
    alpha = 0.12 + 0.40 * abs(frac - 0.5) * 2
    a.get_bbox_patch().set_facecolor(tuple(col * alpha + (1 - alpha)))   # opaque blend with white
    a.get_bbox_patch().set_edgecolor(tuple(col))
    a.set_text(relabel(a.get_text()))
for a in arts:
    if a.get_bbox_patch() is None and a.get_text() in ("True  ", "  False", "True", "False"):
        a.set_text({"True": "yes", "False": "no"}[a.get_text().strip()])
save(fig, "Fig8_decision_tree_depth3.png")
print("figures written")
