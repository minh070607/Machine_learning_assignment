"""Urban infrastructure failure risk."""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split,
                                     StratifiedKFold)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "urbandata.csv")
OUT = "out"
os.makedirs(OUT, exist_ok=True)

NUM = ["material_flexibility", "structural_mass_ratio", "recent_precipitation",
       "infrastructure_age", "surface_debris", "vibration_exposure",
       "asset_density", "moisture_stress"]
R = {}  # every number quoted on the poster is stored here

# 1. audit
raw = pd.read_csv(RAW)
R["n_rows"], R["n_cols"] = raw.shape
R["class_counts_raw"] = raw.failure.value_counts().sort_index().to_dict()
R["missing_per_col"] = {c: int(v) for c, v in raw.isna().sum().items() if v}
R["missing_cells"] = int(raw.isna().sum().sum())
R["rows_with_missing"] = int(raw.isna().any(axis=1).sum())
R["season_levels_raw"] = raw.inspection_season.value_counts().to_dict()
R["window_levels_raw"] = raw.inspection_window.value_counts().to_dict()
R["duplicates"] = int(raw.duplicated().sum())
mf = raw.material_flexibility
R["mf_outliers"] = mf[mf > 60].round(3).tolist()
R["mf_outlier_rows"] = (mf[mf > 60].index + 2).tolist()  # line numbers in csv (header = line 1)
R["mf_max_valid"] = round(float(mf[mf <= 60].max()), 2)
R["mf_min"] = round(float(mf.min()), 2)
# consistency check: material_flexibility vs surface_debris (very highly correlated)
ok = mf <= 60
R["r_mf_sd"] = round(float(np.corrcoef(mf[ok], raw.surface_debris[ok])[0, 1]), 3)
b1, b0 = np.polyfit(raw.surface_debris[ok], mf[ok], 1)
R["mf_expected_from_sd"] = [round(b0 + b1 * v, 1) for v in raw.surface_debris[~ok]]
R["recent_precip_zeros"] = int((raw.recent_precipitation == 0).sum())
R["age_top2"] = sorted(raw.infrastructure_age.dropna().round(1).tolist())[-3:]

# 2. cleaning (rule based, no statistics)
df = raw.copy()
df["inspection_season"] = df.inspection_season.replace({"sumer": "summer"})
df["inspection_window"] = df.inspection_window.replace({"morni7ng": "morning"})
df.loc[df.material_flexibility > 60, "material_flexibility"] = np.nan
R["missing_after_rules"] = int(df[NUM].isna().sum().sum())

# 3. split
X = df.drop(columns=["failure"])
y = df.failure
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y,
                                      random_state=SEED)
R["n_train"], R["n_test"] = len(Xtr), len(Xte)
R["train_counts"] = ytr.value_counts().sort_index().to_dict()
R["test_counts"] = yte.value_counts().sort_index().to_dict()
R["train_medians"] = Xtr[NUM].median().round(3).to_dict()
R["mf_outliers_in"] = {"train": int(raw.loc[Xtr.index, "material_flexibility"].gt(60).sum()),
                       "test": int(raw.loc[Xte.index, "material_flexibility"].gt(60).sum())}

# 4. screening on TRAIN only
tr = Xtr.assign(failure=ytr)
screen = {}
for c in ["inspection_season", "inspection_window", "inspector_id"]:
    ct = pd.crosstab(tr[c], tr.failure)
    chi2, p, dof, _ = chi2_contingency(ct)
    screen[c] = {"chi2": round(chi2, 2), "dof": int(dof), "p": float(f"{p:.3g}"),
                 "rate": (tr.groupby(c).failure.mean() * 100).round(1).to_dict(),
                 "n": tr[c].value_counts().to_dict()}
R["screen"] = screen
R["corr_with_failure_train"] = tr[NUM].corrwith(tr.failure).round(3).to_dict()
cm_ = tr[NUM].corr()
pairs = [(a, b, round(cm_.loc[a, b], 3)) for i, a in enumerate(NUM) for b in NUM[i + 1:]
         if abs(cm_.loc[a, b]) > 0.9]
R["high_corr_pairs_train"] = pairs
R["class_means_train"] = tr.groupby("failure")[NUM].mean().round(2).to_dict()
R["season_rate_all"] = (df.groupby("inspection_season").failure.mean() * 100).round(1).to_dict()
R["season_n_all"] = df.inspection_season.value_counts().to_dict()
R["season_fail_all"] = df.groupby("inspection_season").failure.sum().to_dict()


# 5. models
def preprocessor(cats, scale=True):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    parts = [("num", Pipeline(steps), NUM)]
    if cats:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    return ColumnTransformer(parts)


def lr(C, l1):
    return LogisticRegression(C=C, l1_ratio=l1, solver="liblinear", max_iter=10000, random_state=SEED)


def tree(depth, leaf):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                  criterion="gini", random_state=SEED)


def mlp(h, alpha):
    return MLPClassifier(hidden_layer_sizes=h, alpha=alpha, activation="relu",
                         solver="lbfgs", max_iter=5000, random_state=SEED)


GRID = []
for l1 in (0, 1):
    for C in (0.001, 0.01, 0.1, 1, 10, 100):
        GRID.append(("Logistic Regression", {"penalty": "L1" if l1 else "L2", "C": C}, lr(C, l1), True))
for depth in (2, 3, 4, 5, 6, 8, None):
    for leaf in (1, 5, 10, 20):
        GRID.append(("Decision Tree", {"max_depth": depth if depth else "none", "min_samples_leaf": leaf},
                     tree(depth, leaf), False))
for h in ((3,), (5,), (10,), (20,), (50,), (10, 10)):
    for alpha in (0.0001, 0.001, 0.01, 0.1, 1, 10):
        GRID.append(("Neural Network", {"hidden": "-".join(map(str, h)), "alpha": alpha}, mlp(h, alpha), True))

CV = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED)
SCORING = {"auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision",
           "acc": "accuracy", "bacc": "balanced_accuracy"}
CATS = ["inspection_season"]


def cv_score(model, scale, cats, X_, y_):
    pipe = Pipeline([("prep", preprocessor(cats, scale)), ("model", clone(model))])
    s = cross_validate(pipe, X_, y_, cv=CV, scoring=SCORING, return_train_score=True, n_jobs=2)
    row = {}
    for k in SCORING:
        row[f"cv_{k}_mean"] = s[f"test_{k}"].mean()
        row[f"cv_{k}_sd"] = s[f"test_{k}"].std(ddof=1)
    row["train_auc_mean"] = s["train_auc"].mean()
    return row


grid_file = f"{OUT}/grid_results.csv"
if os.path.exists(grid_file):
    res = pd.read_csv(grid_file)
else:
    rows = []
    for fam, params, model, scale in GRID:
        r = cv_score(model, scale, CATS, Xtr, ytr)
        rows.append({"model": fam, **{f"p_{k}": v for k, v in params.items()}, **r})
        print(fam, params, round(r["cv_auc_mean"], 4))
    res = pd.DataFrame(rows)
    res.to_csv(grid_file, index=False)

R["n_configs"] = res.model.value_counts().to_dict()
best = {}
for fam in ["Logistic Regression", "Decision Tree", "Neural Network"]:
    sub = res[res.model == fam]
    best[fam] = sub.loc[sub.cv_auc_mean.idxmax()]
R["best"] = {f: {k: (v if not isinstance(v, float) else round(v, 4)) for k, v in b.dropna().items()}
             for f, b in best.items()}
print(json.dumps(R["best"], indent=1, default=str))
json.dump(R, open(f"{OUT}/numbers_part1.json", "w"), indent=1, default=str)


# 5b. feature-set ablation (best config per family)
FEATURE_SETS = {
    "8 numeric only": [],
    "8 numeric + season (chosen)": ["inspection_season"],
    "+ inspection_window": ["inspection_season", "inspection_window"],
    "+ window + inspector_id": ["inspection_season", "inspection_window", "inspector_id"],
}
BEST_MODELS = {
    "Logistic Regression": (lr(1, 1), True),
    "Decision Tree": (tree(5, 10), False),
    "Neural Network": (mlp((10, 10), 10), True),
}
abl_file = f"{OUT}/ablation.csv"
if os.path.exists(abl_file):
    abl = pd.read_csv(abl_file)
else:
    rows = []
    Xtr_cat = Xtr.copy()
    Xtr_cat["inspector_id"] = Xtr_cat.inspector_id.astype(str)
    for fs, cats in FEATURE_SETS.items():
        for fam, (m, sc) in BEST_MODELS.items():
            r = cv_score(m, sc, cats, Xtr_cat, ytr)
            rows.append({"feature_set": fs, "model": fam, **r})
            print(fs, fam, round(r["cv_auc_mean"], 4))
    abl = pd.DataFrame(rows)
    abl.to_csv(abl_file, index=False)
R["ablation"] = abl.pivot(index="feature_set", columns="model", values="cv_auc_mean").round(4).to_dict()


# 6. final model: retrain on ALL training data, test once
def metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "auc": roc_auc_score(y_true, prob), "acc": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "specificity": tn / (tn + fp),
            "f1": f1_score(y_true, pred), "bacc": balanced_accuracy_score(y_true, pred),
            "mcc": matthews_corrcoef(y_true, pred)}


final = Pipeline([("prep", preprocessor(CATS, True)), ("model", lr(1, 1))])
final.fit(Xtr, ytr)
p_test = final.predict_proba(Xte)[:, 1]
R["test"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics(yte.values, p_test).items()}

# bootstrap 95% CI on the test set (2000 resamples, stratified by class)
rng = np.random.default_rng(SEED)
yt = yte.values
idx1, idx0 = np.where(yt == 1)[0], np.where(yt == 0)[0]
boots = {"auc": [], "acc": [], "recall": [], "precision": [], "f1": []}
for _ in range(2000):
    ii = np.concatenate([rng.choice(idx1, len(idx1)), rng.choice(idx0, len(idx0))])
    m = metrics(yt[ii], p_test[ii])
    for k in boots:
        boots[k].append(m[k])
R["test_ci95"] = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
                  for k, v in boots.items()}

# the two runners-up, for the record only (NOT used for selection)
for fam, (m, sc) in BEST_MODELS.items():
    p = Pipeline([("prep", preprocessor(CATS, sc)), ("model", clone(m))]).fit(Xtr, ytr)
    R.setdefault("test_all_families_for_record", {})[fam] = round(roc_auc_score(yte, p.predict_proba(Xte)[:, 1]), 4)

# 7. insights
feat_names = NUM + [f"season={v}" for v in final.named_steps["prep"].named_transformers_["cat"].categories_[0]]
coef = final.named_steps["model"].coef_[0]
R["intercept"] = round(float(final.named_steps["model"].intercept_[0]), 3)
R["coef"] = {f: round(float(c), 6) for f, c in zip(feat_names, coef)}
R["odds_ratio"] = {f: round(float(np.exp(c)), 4) for f, c in zip(feat_names, coef)}
R["zeroed_by_L1"] = [f for f, c in zip(feat_names, coef) if c == 0]
R["scaler_sd_train"] = dict(zip(NUM, np.round(final.named_steps["prep"].named_transformers_["num"].named_steps["scale"].scale_, 3)))

pi = permutation_importance(final, Xte, yte, scoring="roc_auc", n_repeats=100, random_state=SEED)
R["perm_importance_test_auc_drop"] = {c: [round(float(m), 4), round(float(s), 4)]
                                      for c, m, s in sorted(zip(Xte.columns, pi.importances_mean, pi.importances_std),
                                                            key=lambda t: -t[1])}

# out-of-fold predictions on the TRAINING set (validation predictions) for threshold + group analysis
oof = cross_val_predict(Pipeline([("prep", preprocessor(CATS, True)), ("model", lr(1, 1))]),
                        Xtr, ytr, cv=StratifiedKFold(10, shuffle=True, random_state=SEED),
                        method="predict_proba")[:, 1]
R["oof_auc"] = round(roc_auc_score(ytr, oof), 4)
R["threshold_oof"] = {str(t): {k: (round(v, 3) if isinstance(v, float) else v)
                               for k, v in metrics(ytr.values, oof, t).items()}
                      for t in (0.5, 0.4, 0.3, 0.2)}


def by_group(Xpart, ytrue, prob, col):
    out = {}
    for g in sorted(Xpart[col].unique()):
        mask = (Xpart[col] == g).values
        m = metrics(ytrue[mask], prob[mask]) if len(set(ytrue[mask])) > 1 else None
        pred = (prob[mask] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(ytrue[mask], pred, labels=[0, 1]).ravel()
        out[str(g)] = {"n": int(mask.sum()), "failures": int(ytrue[mask].sum()),
                       "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
                       "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                       "fpr": round(fp / (fp + tn), 3) if fp + tn else None,
                       "acc": round((tp + tn) / mask.sum(), 3),
                       "mean_pred_prob": round(float(prob[mask].mean()), 3)}
    return out


R["group_test_season"] = by_group(Xte, yte.values, p_test, "inspection_season")
R["group_oof_season"] = by_group(Xtr, ytr.values, oof, "inspection_season")
R["group_oof_window"] = by_group(Xtr, ytr.values, oof, "inspection_window")
R["group_oof_inspector"] = by_group(Xtr, ytr.values, oof, "inspector_id")

# decision trees for interpretability (fitted on all training data)
for d in (3, 5):
    tp_ = Pipeline([("prep", preprocessor(CATS, False)), ("model", tree(d, 10))]).fit(Xtr, ytr)
    names = NUM + [f"season={v}" for v in tp_.named_steps["prep"].named_transformers_["cat"].categories_[0]]
    txt = export_text(tp_.named_steps["model"], feature_names=names, show_weights=True)
    open(f"{OUT}/tree_depth{d}.txt", "w").write(txt)
    R[f"tree_depth{d}_test_auc_for_record"] = round(roc_auc_score(yte, tp_.predict_proba(Xte)[:, 1]), 4)
    R[f"tree_depth{d}_importances"] = dict(sorted(
        {n: round(float(v), 3) for n, v in zip(names, tp_.named_steps["model"].feature_importances_) if v > 0}.items(),
        key=lambda t: -t[1]))

json.dump(R, open(f"{OUT}/numbers.json", "w"), indent=1, default=str)
np.save(f"{OUT}/p_test.npy", p_test)
np.save(f"{OUT}/oof.npy", oof)
np.save(f"{OUT}/y_test.npy", yte.values)
np.save(f"{OUT}/y_train.npy", ytr.values)
print("done")
