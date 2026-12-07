"""Corrected churn-modelling pipeline + leaky-encoding ablation.

Part of: "When Perfect Is Wrong: A Reproduction and Leakage Audit of a Bank
Customer Churn Prediction Pipeline" (Louis Lu, 2026).

Protocol: the train/test split happens BEFORE any statistic is fitted.
Imputation medians and smoothed target encodings are fitted on training data
only (target encoding via 5-fold out-of-fold encoding inside the training set).
The `leaky=True` branch of prep() deliberately reproduces the notebook's
pre-split protocol so the leakage effect can be measured on the same split,
features and model.

Data: expects data/bankChurn.csv and data/ExternalData.csv (teaching-case
dataset, NOT redistributed in this repository - see data/README.md).
Writes results.json in the current working directory.
"""
import pandas as pd, numpy as np, json
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score, average_precision_score,
                             balanced_accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)

R = {}
bc = pd.read_csv('data/bankChurn.csv')
ext = pd.read_csv('data/ExternalData.csv')
df = bc.merge(ext, on='CUST_ID', how='inner')
print("merged:", df.shape)
y_all = df['CHURN_CUST_IND'].astype(int)

def row_features(d):
    d = d.copy()
    def div(a,b):
        return np.where(d[b]>0, d[a]/d[b], 0.0)
    if 'LOCAL_CUR_TRANS_TX_AMT' in d: d['AVG_LOCAL_CUR_TRANS_TX_AMT'] = div('LOCAL_CUR_TRANS_TX_AMT','LOCAL_CUR_TRANS_TX_NUM')
    if 'LOCAL_CUR_LASTSAV_TX_AMT' in d: d['AVG_LOCAL_CUR_LASTSAV_TX_AMT'] = div('LOCAL_CUR_LASTSAV_TX_AMT','LOCAL_CUR_LASTSAV_TX_NUM')
    slopes = [c for c in ['LOCAL_CUR_SAV_SLOPE','LOCAL_BELONEYR_FF_SLOPE','LOCAL_OVEONEYR_FF_SLOPE','LOCAL_SAV_SLOPE','SAV_SLOPE'] if c in d]
    if len(slopes)>=2: d['volatilityMax'] = d[slopes].max(axis=1)
    sums = {'TOTAL_LOCAL_MON_AVG_BAL':['LOCAL_CUR_MON_AVG_BAL','LOCAL_FIX_MON_AVG_BAL'],
            'TOTAL_WITHDRAW_TX_NUM':['LOCAL_CUR_WITHDRAW_TX_NUM','LOCAL_FIX_WITHDRAW_TX_NUM'],
            'TOTAL_WITHDRAW_TX_AMT':['LOCAL_CUR_WITHDRAW_TX_AMT','LOCAL_FIX_WITHDRAW_TX_AMT'],
            'TOTAL_COUNTER_TX_NUM':['COUNTER_NOT_ACCT_TX_NUM','COUNTER_ACCT_TX_NUM'],
            'TOTAL_ALL_TX_NUM':['ATM_ALL_TX_NUM','COUNTER_ALL_TX_NUM'],
            'TOTAL_ACCT_TX_NUM':['ATM_ACCT_TX_NUM','COUNTER_ACCT_TX_NUM'],
            'TOTAL_ACCT_TX_AMT':['ATM_ACCT_TX_AMT','COUNTER_ACCT_TX_AMT'],
            'TOTAL_NOT_ACCT_TX_NUM':['ATM_NOT_ACCT_TX_NUM','COUNTER_NOT_ACCT_TX_NUM']}
    for k,v in sums.items():
        if all(c in d for c in v): d[k] = d[v].sum(axis=1)
    nums = ['LOCAL_SAV_CUR_ALL_BAL','SAV_CUR_ALL_BAL','ASSET_CUR_ALL_BAL','ATM_ALL_TX_NUM','ATM_ACCT_TX_AMT','ATM_NOT_ACCT_TX_NUM']
    dens = ['LOCAL_SAV_MON_AVG_BAL','SAV_MON_AVG_BAL','ASSET_MON_AVG_BAL','TOTAL_ACCT_TX_NUM','TOTAL_ACCT_TX_AMT','TOTAL_NOT_ACCT_TX_NUM']
    for i,(n,dn) in enumerate(zip(nums,dens)):
        if n in d and dn in d: d[f'RATIO_{i}'] = np.where(d[dn]>0, d[n]/d[dn], 0.0)
    if 'LOCAL_CUR_MON_AVG_BAL_PROP' in d: d = d.drop(columns=['LOCAL_CUR_MON_AVG_BAL_PROP'])
    return d

df = row_features(df)
X_all = df.drop(columns=['CHURN_CUST_IND','CUST_ID'])
import pandas.api.types as _t
cat_cols = [c for c in X_all.columns if not _t.is_numeric_dtype(X_all[c])]
num_cols = [c for c in X_all.columns if c not in cat_cols]
print("cat cols:", len(cat_cols), cat_cols)
print("num cols:", len(num_cols))

Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.25, random_state=10, stratify=y_all)
print("train/test:", Xtr.shape, Xte.shape, "test churn rate:", yte.mean().round(4))

def prep(Xtr, Xte, ytr, leaky=False):
    Xtr, Xte = Xtr.copy(), Xte.copy()
    global_rate = ytr.mean()
    # numeric: median impute (train-fit unless leaky uses combined - notebook imputed pre-split on all)
    for c in num_cols:
        med_src = pd.concat([Xtr[c], Xte[c]]) if leaky else Xtr[c]
        med = med_src.median()
        Xtr[c] = Xtr[c].fillna(med); Xte[c] = Xte[c].fillna(med)
    # target encoding with smoothing m=10
    m = 10
    for c in cat_cols:
        if leaky:
            full = pd.concat([Xtr[c], Xte[c]]); yfull = pd.concat([ytr, yte])
            stats = yfull.groupby(full).agg(['sum','count'])
            enc = (stats['sum'] + m*global_rate) / (stats['count'] + m)
            Xtr[c] = Xtr[c].map(enc).fillna(global_rate); Xte[c] = Xte[c].map(enc).fillna(global_rate)
        else:
            # out-of-fold encoding for train
            skf = StratifiedKFold(5, shuffle=True, random_state=10)
            oof = pd.Series(index=Xtr.index, dtype=float)
            for tri, vai in skf.split(Xtr, ytr):
                stats = ytr.iloc[tri].groupby(Xtr[c].iloc[tri]).agg(['sum','count'])
                enc = (stats['sum'] + m*global_rate) / (stats['count'] + m)
                oof.iloc[vai] = Xtr[c].iloc[vai].map(enc)
            Xtr[c] = oof.fillna(global_rate)
            grp = pd.DataFrame({'c': Xtr[c].values, 'y': ytr.values}).groupby('c')['y'].agg(['sum','count'])
            enc_full = (grp['sum'] + m*global_rate) / (grp['count'] + m)
            Xte[c] = Xte[c].map(enc_full).fillna(global_rate)
    # drop constants based on train
    const = [c for c in Xtr.columns if Xtr[c].nunique()<=1]
    Xtr = Xtr.drop(columns=const); Xte = Xte.drop(columns=const)
    return Xtr.astype(float), Xte.astype(float), const

def evaluate(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    p = model.predict(Xte); pp = model.predict_proba(Xte)[:,1]
    order = np.argsort(-pp); k = int(0.1*len(yte))
    lift10 = yte.values[order[:k]].mean() / yte.mean()
    return {'acc': round(accuracy_score(yte,p),4), 'auc': round(roc_auc_score(yte,pp),4),
            'pr_auc': round(average_precision_score(yte,pp),4), 'bal_acc': round(balanced_accuracy_score(yte,p),4),
            'f1': round(f1_score(yte,p),4), 'precision': round(precision_score(yte,p),4),
            'recall': round(recall_score(yte,p),4), 'cm': confusion_matrix(yte,p).tolist(),
            'lift_top10pct': round(float(lift10),2)}, pp

# ---- Corrected pipeline ----
Xtr_c, Xte_c, const = prep(Xtr, Xte, ytr, leaky=False)
print("dropped constants:", const, "| final features:", Xtr_c.shape[1])
res, _ = evaluate(GradientBoostingClassifier(random_state=10), Xtr_c, ytr, Xte_c, yte)
R['corrected_GBM_default'] = res; print("Corrected GBM default:", res)
sc = StandardScaler(); Xtr_s = sc.fit_transform(Xtr_c); Xte_s = sc.transform(Xte_c)
lr = LogisticRegression(class_weight='balanced', max_iter=1000).fit(Xtr_s, ytr)
p = lr.predict(Xte_s); pp = lr.predict_proba(Xte_s)[:,1]
order = np.argsort(-pp); k = int(0.1*len(yte))
R['corrected_LR_balanced'] = {'acc': round(accuracy_score(yte,p),4), 'auc': round(roc_auc_score(yte,pp),4),
    'pr_auc': round(average_precision_score(yte,pp),4), 'bal_acc': round(balanced_accuracy_score(yte,p),4),
    'f1': round(f1_score(yte,p),4), 'precision': round(precision_score(yte,p),4), 'recall': round(recall_score(yte,p),4),
    'cm': confusion_matrix(yte,p).tolist(), 'lift_top10pct': round(float(yte.values[order[:k]].mean()/yte.mean()),2)}
print("Corrected LR balanced:", R['corrected_LR_balanced'])

grid = GridSearchCV(GradientBoostingClassifier(random_state=10),
        {'n_estimators':[60,100],'max_depth':[2,3],'min_samples_split':[100,200]},
        scoring='roc_auc', cv=3).fit(Xtr_c, ytr)
print("tuned best:", grid.best_params_, round(grid.best_score_,4))
res_t, pp_t = evaluate(grid.best_estimator_, Xtr_c, ytr, Xte_c, yte)
R['corrected_GBM_tuned'] = res_t; R['tuned_params'] = grid.best_params_; R['tuned_cv_auc'] = round(grid.best_score_,4)
print("Corrected GBM tuned (test):", res_t)
gbm = grid.best_estimator_
imp = pd.Series(gbm.feature_importances_, index=Xtr_c.columns).sort_values(ascending=False)
R['top_features'] = {k: round(float(v),4) for k,v in imp.head(15).items()}
print("Top features:", R['top_features'])

# ---- Leaky-TE ablation (same split, same GBM) ----
Xtr_l, Xte_l, _ = prep(Xtr, Xte, ytr, leaky=True)
res_l, _ = evaluate(GradientBoostingClassifier(random_state=10), Xtr_l, ytr, Xte_l, yte)
R['leakyTE_GBM_default'] = res_l; print("Leaky-TE GBM default:", res_l)

json.dump(R, open('results.json','w'), indent=2)
print("SAVED results.json")
