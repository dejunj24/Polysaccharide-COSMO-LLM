import argparse, os, time
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, roc_auc_score,
                             mean_absolute_error, r2_score)
from xgboost import XGBClassifier, XGBRegressor

ap = argparse.ArgumentParser(description="Run 5-fold group-CV XGBoost classifier and regressor baselines.")
ap.add_argument("--data_dir", default="data", help="Directory containing main_features.csv and main_dataset_2100.csv")
ap.add_argument("--out_dir", default="results/xgboost", help="Output directory for OOF predictions and summary table")
ap.add_argument("--n_jobs", type=int, default=8, help="Number of parallel threads for XGBoost")
ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output CSV files")
args = ap.parse_args()

out_files = [
    os.path.join(args.out_dir, "table_xgboost.csv"),
    os.path.join(args.out_dir, "xgb_rows_solvent.csv"),
    os.path.join(args.out_dir, "xgb_rows_polymer.csv"),
]
if not args.overwrite:
    for o in out_files:
        assert not os.path.exists(o), f"{o} exists, refusing to overwrite (use --overwrite)"
os.makedirs(args.out_dir, exist_ok=True)
SEEDS = [42, 123, 999]
HP = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
          colsample_bytree=0.5, tree_method="hist", n_jobs=args.n_jobs)
EXTRAP = ["P09","P33","P39"]

F = pd.read_csv(os.path.join(args.data_dir, "main_features.csv"))
META = ["polymer_id","solvent","chi","label","borderline","fold_solvent","fold_polymer"]
XC = [c for c in F.columns if c not in META]
assert len(F)==2100 and len(XC)==2067, len(XC)
assert all(c=="T_C" or c.startswith(("poly_","solv_")) for c in XC)
assert not any(k in XC for k in ("chi","label","borderline","fold_solvent","fold_polymer"))
D = pd.read_csv(os.path.join(args.data_dir, "main_dataset_2100.csv"))
assert (D.polymer_id.values==F.polymer_id.values).all() and (D.solvent_id.values==F.solvent.values).all() \
    and (D.T_C.values==F.T_C.values).all(), "feature/dataset row misalignment"
assert np.allclose(D.chi.values, F.chi.values)
F["solvent_class"] = D.solvent_class.values
X = F[XC].values.astype(np.float32); chi = F.chi.values; y = F.label.values.astype(int)

def cls_m(yt, pred, score):
    return dict(Acc=accuracy_score(yt,pred), F1=f1_score(yt,pred,zero_division=0),
                MCC=matthews_corrcoef(yt,pred),
                AUC=roc_auc_score(yt,score) if len(set(yt))>1 else np.nan)
def reg_m(ct, p): return dict(MAE=mean_absolute_error(ct,p), R2=r2_score(ct,p))

OOF = {}      # scheme -> dict of arrays
t0 = time.time()
for scheme, fcol, key in (("solvent","fold_solvent","solvent"), ("polymer","fold_polymer","polymer_id")):
    folds = F[fcol].values
    o = {"clf":{}, "reg":{}, "maj":np.zeros(len(F)), "mean":np.zeros(len(F))}
    for s in SEEDS: o["clf"][s] = np.full(len(F), np.nan); o["reg"][s] = np.full(len(F), np.nan)
    filled = np.zeros(len(F), int)
    for k in range(1,6):
        te = folds==k; tr = ~te
        assert te.sum()==420 and tr.sum()==1680
        assert not (set(F.loc[te,key]) & set(F.loc[tr,key])), f"LEAK {scheme} fold {k}"
        filled[te] += 1
        o["maj"][te] = int(round(y[tr].mean()))          # majority class of the training split
        o["mean"][te] = chi[tr].mean()
        for s in SEEDS:
            c = XGBClassifier(**HP, random_state=s).fit(X[tr], y[tr])
            r = XGBRegressor(**HP, random_state=s).fit(X[tr], chi[tr])
            o["clf"][s][te] = c.predict_proba(X[te])[:,1]; o["reg"][s][te] = r.predict(X[te])
        print(f"[{scheme}] fold {k} done ({time.time()-t0:.0f}s)", flush=True)
    assert (filled==1).all()
    for s in SEEDS: assert not np.isnan(o["clf"][s]).any() and not np.isnan(o["reg"][s]).any()
    OOF[scheme] = o
    rows = F[["polymer_id","solvent","T_C","chi","label",fcol]].rename(columns={fcol:"fold"}).copy()
    rows["maj_pred"] = o["maj"]; rows["mean_chi_pred"] = o["mean"]
    for s in SEEDS: rows[f"clf_prob_s{s}"] = o["clf"][s]; rows[f"reg_chi_s{s}"] = o["reg"][s]
    rows.to_csv(os.path.join(args.out_dir, f"xgb_rows_{scheme}.csv"), index=False)

# ---------- pooled metrics over seeds ----------
def fold_stat(scheme, fcol, fn):
    """mean/SD over 5 folds of a seed-averaged metric"""
    vals = []
    for k in range(1,6):
        te = F[fcol].values==k; vals.append(fn(te))
    return np.mean(vals), np.std(vals, ddof=1)

long = []
for scheme, fcol in (("solvent","fold_solvent"),("polymer","fold_polymer")):
    o = OOF[scheme]
    per_seed = {"XGBClassifier":[], "XGBRegressor>=0.5":[], "XGBRegressor(chi)":[]}
    for s in SEEDS:
        per_seed["XGBClassifier"].append(cls_m(y, (o["clf"][s]>=0.5).astype(int), o["clf"][s]))
        per_seed["XGBRegressor>=0.5"].append(cls_m(y, (o["reg"][s]>=0.5).astype(int), o["reg"][s]))
        per_seed["XGBRegressor(chi)"].append(reg_m(chi, o["reg"][s]))
    per_seed["Majority-class"] = [dict(**cls_m(y, o["maj"].astype(int), np.full(len(y),0.5)))]
    per_seed["Mean-chi"] = [reg_m(chi, o["mean"])]
    for model, lst in per_seed.items():
        for met in lst[0]:
            v = np.array([d[met] for d in lst])
            long.append(dict(scheme=scheme, model=model, metric=met, kind="pooled_over_seeds",
                             mean=v.mean(), sd=(v.std(ddof=1) if len(v)>1 else 0.0)))
    # fold-level mean±SD (seed-averaged predictions)
    pc = np.mean([o["clf"][s] for s in SEEDS], axis=0); pr = np.mean([o["reg"][s] for s in SEEDS], axis=0)
    fl = F[fcol].values
    for model, fn in (("XGBClassifier", lambda te: cls_m(y[te], (pc[te]>=0.5).astype(int), pc[te])),
                      ("XGBRegressor>=0.5", lambda te: cls_m(y[te], (pr[te]>=0.5).astype(int), pr[te])),
                      ("XGBRegressor(chi)", lambda te: reg_m(chi[te], pr[te]))):
        per_fold = [fn(fl==k) for k in range(1,6)]
        for met in per_fold[0]:
            v = np.array([d[met] for d in per_fold])
            long.append(dict(scheme=scheme, model=model, metric=met, kind="fold_mean_sd",
                             mean=v.mean(), sd=v.std(ddof=1)))
    # cutoff sensitivity on the same OOF predictions (no retraining)
    for cut in (0.4, 0.5, 0.6):
        yc = (chi>=cut).astype(int)
        for model, pred in (("XGBRegressor>=cut", [(o["reg"][s]>=cut).astype(int) for s in SEEDS]),):
            for met in ("Acc","F1","MCC"):
                v = np.array([cls_m(yc, p, p)[met] for p in pred])
                long.append(dict(scheme=scheme, model=f"{model} (cut={cut})", metric=met,
                                 kind="cutoff_sensitivity", mean=v.mean(), sd=v.std(ddof=1)))
        maj = int(round(yc.mean()))
        long.append(dict(scheme=scheme, model=f"Majority (cut={cut})", metric="Acc",
                         kind="cutoff_sensitivity", mean=float((yc==maj).mean()), sd=0.0))
T = pd.DataFrame(long); T.to_csv(os.path.join(args.out_dir, "table_xgboost.csv"), index=False)

pd.set_option("display.width", 200)
for scheme in ("solvent","polymer"):
    print(f"\n===== LEAVE-{scheme.upper()}-OUT: pooled OOF (mean ± SD over seeds {SEEDS}) =====")
    t = T[(T.scheme==scheme)&(T.kind=="pooled_over_seeds")]
    for model in ["Majority-class","Mean-chi","XGBClassifier","XGBRegressor>=0.5","XGBRegressor(chi)"]:
        m = t[t.model==model]
        print(f"{model:20s}", "  ".join(f"{r.metric} {r['mean']:.3f}±{r.sd:.3f}" for _,r in m.iterrows()))
    print(f"-- fold-level mean±SD over 5 folds (seed-averaged) --")
    t = T[(T.scheme==scheme)&(T.kind=="fold_mean_sd")]
    for model in ["XGBClassifier","XGBRegressor>=0.5","XGBRegressor(chi)"]:
        m = t[t.model==model]
        print(f"{model:20s}", "  ".join(f"{r.metric} {r['mean']:.3f}±{r.sd:.3f}" for _,r in m.iterrows()))
    print("-- cutoff sensitivity (Acc/F1/MCC; majority Acc) --")
    t = T[(T.scheme==scheme)&(T.kind=="cutoff_sensitivity")]
    for model in t.model.unique():
        m = t[t.model==model]
        print(f"{model:28s}", "  ".join(f"{r.metric} {r['mean']:.3f}" for _,r in m.iterrows()))

# ---------- breakdowns (seed-averaged predictions) ----------
o = OOF["polymer"]; pr = np.mean([o["reg"][s] for s in SEEDS], axis=0); pc = np.mean([o["clf"][s] for s in SEEDS], axis=0)
B = F[["polymer_id"]].copy(); B["chi"]=chi; B["y"]=y; B["pr"]=pr; B["pc"]=pc
def grp(g):
    return pd.Series(dict(n=len(g), MAE=mean_absolute_error(g.chi,g.pr),
        AccReg=((g.pr>=0.5).astype(int)==g.y).mean(), AccClf=((g.pc>=0.5).astype(int)==g.y).mean()))
print("\n===== LEAVE-POLYMER-OUT per polymer (seed-averaged) =====")
pp = B.groupby("polymer_id").apply(grp); print(pp.round(3).to_string())
B["grp"] = np.where(B.polymer_id.isin(EXTRAP), "extrapolative(P09,P33,P39)", "interpolative(other 12)")
print("\n", B.groupby("grp").apply(grp).round(3).to_string())
twins = B[B.polymer_id.isin(["P01","P02","P25","P36"])]
print("\ntwin set P01/P02/P25/P36 pooled: MAE %.3f  R2 %.3f" % (mean_absolute_error(twins.chi,twins.pr), r2_score(twins.chi,twins.pr)))

o = OOF["solvent"]; pr = np.mean([o["reg"][s] for s in SEEDS], axis=0); pc = np.mean([o["clf"][s] for s in SEEDS], axis=0)
B = F[["solvent","solvent_class"]].copy(); B["chi"]=chi; B["y"]=y; B["pr"]=pr; B["pc"]=pc
print("\n===== LEAVE-SOLVENT-OUT per solvent class (seed-averaged) =====")
print(B.groupby("solvent_class").apply(grp).round(3).to_string())
print("\n===== LEAVE-SOLVENT-OUT: anchors =====")
print(B[B.solvent.isin(["water","heptane","hexane","cyclohexane","ccl4"])].groupby("solvent").apply(grp).round(3).to_string())
print(f"\nWROTE {args.out_dir}/table_xgboost.csv, xgb_rows_solvent.csv, xgb_rows_polymer.csv | total {time.time()-t0:.0f}s")
