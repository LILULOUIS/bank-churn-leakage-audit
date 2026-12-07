"""Reproduction check of the teaching-case notebook's headline result.

The notebook reports test accuracy 1.0 / CV ROC AUC 1.0. This script reruns
its procedure (same split seed, same default and tuned Gradient Boosting
settings) on the notebook's own processed modelling file, and scans for any
single feature with suspicious univariate predictive power.

Data: expects data/modelData.csv - the processed modelling file exported
from the notebook (teaching-case material, NOT redistributed in this
repository - see data/README.md).
"""
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

md = pd.read_csv('data/modelData.csv')
md = md.drop(columns=[c for c in md.columns if c.startswith('Unnamed')])
y = md['CHURN_CUST_IND']; X = md.drop(columns=['CHURN_CUST_IND','CUST_ID'])
print("modelData features:", X.shape[1])

# 1) reproduce notebook: split rs=10, default GBM rs=10
Xtr,Xte,ytr,yte = train_test_split(X,y,random_state=10)
g = GradientBoostingClassifier(random_state=10).fit(Xtr,ytr)
p = g.predict(Xte); pp = g.predict_proba(Xte)[:,1]
print(f"REPRO default GBM: acc={accuracy_score(yte,p):.4f} auc={roc_auc_score(yte,pp):.4f}")

# tuned params from notebook
g2 = GradientBoostingClassifier(learning_rate=0.1, min_samples_split=100, min_samples_leaf=20,
                                max_depth=3, max_features='sqrt', n_estimators=60, random_state=10).fit(Xtr,ytr)
p2 = g2.predict(Xte); pp2 = g2.predict_proba(Xte)[:,1]
print(f"REPRO tuned GBM:   acc={accuracy_score(yte,p2):.4f} auc={roc_auc_score(yte,pp2):.4f}")

# 2) single-feature AUC on full data
aucs = {}
for c in X.columns:
    v = X[c]
    if v.nunique() > 1:
        try: aucs[c] = roc_auc_score(y, v)
        except Exception: pass
s = pd.Series(aucs); s = np.maximum(s, 1-s)
top = s.sort_values(ascending=False).head(15)
print("\nTop single-feature AUCs (|auc-0.5| oriented):")
for k,v in top.items(): print(f"  {k}: {v:.4f}  nunique={X[k].nunique()}")
