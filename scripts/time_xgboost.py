"""Times the XGBoost baseline (30 fits: 2 splits x 5 folds x 3 seeds, classifier + regressor) for Table S8.
usage (from repo root): python scripts/time_xgboost.py [data/main_features.csv] [--n_jobs 4]"""
import sys, time, numpy as np, pandas as pd
from xgboost import XGBClassifier, XGBRegressor
args = [a for a in sys.argv[1:] if not a.startswith('--')]
NJ = int(sys.argv[sys.argv.index('--n_jobs') + 1]) if '--n_jobs' in sys.argv else 4
if '--n_jobs' in sys.argv: args.remove(str(NJ))
df = pd.read_csv(args[0] if args else 'data/main_features.csv')
feat = [c for c in df.columns if c not in ('polymer_id','solvent','T_C','chi','label','borderline','fold_solvent','fold_polymer')]
feat = ['T_C'] + feat
X = df[feat].values.astype(np.float32); y = df.label.values; chi = df.chi.values
HP = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, tree_method="hist", n_jobs=NJ)
print('n_features', X.shape)
fit_t = []; pred_t = []
t0 = time.time()
for fcol in ('fold_polymer','fold_solvent'):
    for k in range(1,6):
        tr = df[fcol].values != k; te = ~tr
        for s in (42,123,999):
            a = time.time(); c = XGBClassifier(**HP, random_state=s).fit(X[tr], y[tr]); r = XGBRegressor(**HP, random_state=s).fit(X[tr], chi[tr]); fit_t.append(time.time()-a)
            a = time.time(); c.predict_proba(X[te]); r.predict(X[te]); pred_t.append(time.time()-a)
print('total_s', round(time.time()-t0,1), 'fits', len(fit_t), 'mean_fit_pair_s', round(np.mean(fit_t),2), 'mean_pred_420rows_s', round(np.mean(pred_t),4))
