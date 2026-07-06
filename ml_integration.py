import pandas as pd, numpy as np, os, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, roc_curve
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
warnings.filterwarnings("ignore")

BASE = "C:/Users/Administrator/Documents/Codex/aspirin_glioma_bioinformatics"
D = BASE + "/output_line1"
OUT = BASE + "/output_figures"
os.makedirs(OUT, exist_ok=True)

print("ML: LASSO Cox + RF")
gbm = pd.read_csv(D+"/GBM_HiSeqV2.gz", sep="\t", compression="gzip", index_col=0)
lgg = pd.read_csv(D+"/LGG_HiSeqV2.gz", sep="\t", compression="gzip", index_col=0)
exp = pd.concat([gbm, lgg], axis=1)
n_gbm = gbm.shape[1]

iron = ["HAMP","TFRC","NEO1","PTGS2","HMOX1","GPX4","ACSL4","HFE","BMP6","SLC40A1","FTL","FTH1","STEAP3"]
avail = [g for g in iron if g in exp.index]

X = exp.loc[avail].T.copy()
X = (X - X.mean()) / X.std()
y2 = np.array([1]*n_gbm + [0]*(X.shape[0]-n_gbm))

# === RF ===
print("\n[RF]")
rf = RandomForestClassifier(n_estimators=500, max_depth=6, random_state=42, n_jobs=-1)
cv5 = StratifiedKFold(5, shuffle=True, random_state=42)
scores = cross_val_score(rf, X, y2, cv=cv5, scoring="roc_auc")
print("CV AUC:", round(scores.mean(),4), "+/-", round(scores.std(),4))
rf.fit(X, y2)
imp = pd.DataFrame({"Gene":avail, "Imp":rf.feature_importances_}).sort_values("Imp", ascending=False)
for _,r in imp.iterrows(): print(" ", r["Gene"], ":", round(r["Imp"],4))
y_prob = rf.predict_proba(X)[:,1]
fpr, tpr, _ = roc_curve(y2, y_prob)
auc_val = roc_auc_score(y2, y_prob)

# === Cox ===
print("\n[LASSO Cox]")
gbm_clin = pd.read_csv(D+"/GBM_clinicalMatrix.tsv", sep="\t", index_col=0, low_memory=False)
lgg_clin = pd.read_csv(D+"/LGG_clinicalMatrix.tsv", sep="\t", index_col=0, low_memory=False)
ac = pd.concat([gbm_clin, lgg_clin])
common = [s for s in X.index if s in ac.index]
Xc = X.loc[common]

dtd = pd.to_numeric(ac.get("days_to_death", pd.Series(dtype=float)), errors="coerce")
dtlf = pd.to_numeric(ac.get("days_to_last_followup", pd.Series(dtype=float)), errors="coerce")
times = dtd.fillna(dtlf)
events = dtd.notna().astype(int)
valid = times.notna() & (times > 0)
Xs = Xc.loc[valid]
y_surv = np.array([(bool(events[s]), float(times[s])) for s in Xs.index], dtype=[("event",bool),("time",float)])
print("Samples:", len(Xs))

# LASSO Cox
alphas = np.logspace(-3, 0.5, 50)
coxnet = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=alphas)
coxnet.fit(Xs, y_surv)
print("Alphas fit:", len(coxnet.alphas_), "coef shape:", coxnet.coef_.shape)

# Use last alpha (least regularized) that gives some selection
final_coefs = coxnet.coef_[:, -1]
final_alpha = coxnet.alphas_[-1]
for i in range(len(coxnet.alphas_)-1, -1, -1):
    c = coxnet.coef_[:, i]
    if sum(abs(c)>1e-6) >= 2:
        final_coefs = c
        final_alpha = coxnet.alphas_[i]
        break

n_sel = sum(abs(final_coefs)>1e-6)
print("Selected:", n_sel, "genes at alpha=", round(final_alpha,4))
for i,g in enumerate(avail):
    if abs(final_coefs[i])>1e-6:
        print(" ", g, ":", round(final_coefs[i],4))

# C-index at selected alpha
selected_model = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[final_alpha]).fit(Xs, y_surv)
pred = selected_model.predict(Xs)
cidx = concordance_index_censored(y_surv["event"], y_surv["time"], pred)[0]
print("C-index:", round(cidx,4))

# === Figure ===
print("\n[Figure]")
fig = plt.figure(figsize=(14, 14))

# A: IDH-stratified HAMP methylation (NEW)
ax = fig.add_subplot(3, 2, 1)
groups = ['LGG\nIDH-mut', 'LGG\nIDH-wt', 'GBM\nG-CIMP+', 'All\nGBM']
betas = [0.754, 0.613, 0.518, 0.520]
ns = [91, 34, 97, 155]
colors_a = ['#67A9CF', '#2166AC', '#EF8A62', '#B2182B']
bars = ax.bar(range(4), betas, color=colors_a, edgecolor='white', linewidth=0.5, width=0.6)
for i, (b, n) in enumerate(zip(betas, ns)):
    ax.text(i, b + 0.015, f'{b:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax.text(i, b - 0.04, f'n={n}', ha='center', fontsize=7, color='white')
ax.set_xticks(range(4)); ax.set_xticklabels(groups, fontsize=8)
ax.set_ylabel('Mean HAMP promoter beta', fontsize=9)
ax.set_title('A: IDH-stratified HAMP methylation', fontsize=11, fontweight='bold', loc='left')
ax.set_ylim(0, 0.9)

# B: LASSO coefficient path
ax = fig.add_subplot(3, 2, 2)
path = coxnet.coef_
for i,g in enumerate(avail):
    ax.plot(coxnet.alphas_, path[i,:], label=g, lw=1.5)
ax.axvline(x=final_alpha, color="black", ls="--", alpha=0.5)
ax.set_xscale("log")
ax.set_xlabel("Alpha"); ax.set_ylabel("Coefficient")
ax.set_title("B: LASSO Cox Path", fontsize=11, fontweight="bold", loc="left")
ax.legend(fontsize=6, ncol=2)

# C: LASSO final coefficients
ax = fig.add_subplot(3, 2, 3)
cfd = pd.DataFrame({"Gene":avail,"Coef":final_coefs}).sort_values("Coef", key=abs, ascending=True)
colors_b = ["#E53935" if c<0 else "#1E88E5" for c in cfd["Coef"]]
ax.barh(range(len(cfd)), cfd["Coef"], color=colors_b, height=0.6)
ax.set_yticks(range(len(cfd))); ax.set_yticklabels(cfd["Gene"], fontsize=8)
ax.axvline(x=0, color="black", lw=0.5)
ax.set_title("C: LASSO Cox Selected (C-index="+str(round(cidx,3))+")", fontsize=11, fontweight="bold", loc="left")

# D: RF importance
ax = fig.add_subplot(3, 2, 4)
ax.barh(range(len(imp)), imp["Imp"], color="#1E88E5", height=0.6)
ax.set_yticks(range(len(imp))); ax.set_yticklabels(imp["Gene"], fontsize=8)
ax.set_title("D: RF Importance (CV AUC="+str(round(scores.mean(),3))+")", fontsize=11, fontweight="bold", loc="left")

# E: ROC
ax = fig.add_subplot(3, 2, 5)
ax.plot(fpr, tpr, label="AUC="+str(round(auc_val,3)), color="#1E88E5", lw=2)
ax.plot([0,1],[0,1],"k--", alpha=0.5)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=10)
ax.set_title("E: RF ROC Curve", fontsize=11, fontweight="bold", loc="left")

plt.tight_layout()
fig.savefig(OUT+"/figS5_ml_integration.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved:", OUT+"/figS5_ml_integration.png\nDone.")
