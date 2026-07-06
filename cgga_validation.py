import pandas as pd, numpy as np, os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, spearmanr
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
warnings.filterwarnings("ignore")
BASE="C:/Users/Administrator/Documents/Codex/aspirin_glioma_bioinformatics"
DATA=BASE+"/cgga_data"
OUT=BASE+"/output_cgga"
os.makedirs(OUT,exist_ok=True)
print("="*60)
print("CGGA External Validation: NEO1/HAMP Axis")
print("mRNAseq_693 (693 samples)")
print("="*60)
print("\n[1] Loading CGGA data...")
exp=pd.read_csv(DATA+"/CGGA.mRNAseq_693.RSEM-genes.20190909.txt",sep="\t",index_col=0)
clin=pd.read_csv(DATA+"/CGGA.mRNAseq_693.clinical.20190909.txt",sep="\t")
print(f"Expression: {exp.shape}, Clinical: {clin.shape}")
common=[s for s in exp.columns if s in clin["CGGA_ID"].values]
clin_idx=clin.set_index("CGGA_ID").loc[common]
exp=exp[common]
print(f"Common: {len(common)}")
is_gbm=clin_idx["Histology"].str.contains("GBM",na=False)|(clin_idx["Grade"]=="WHO IV")
is_lgg=clin_idx["Grade"].isin(["WHO II","WHO III"])
print(f"GBM: {is_gbm.sum()}, LGG: {is_lgg.sum()}")
key_genes=["HAMP","TFRC","NEO1","PTGS2","HMOX1","GPX4","ACSL4","HFE","BMP6","SLC40A1","FTL","FTH1","STEAP3"]
avail=[g for g in key_genes if g in exp.index]
print(f"Genes: {len(avail)}/{len(key_genes)}")
print("\n[2] GBM vs LGG:")
res_list=[]
for gene in avail:
    g=exp.loc[gene,is_gbm.values]
    l=exp.loc[gene,is_lgg.values]
    s,p=mannwhitneyu(g,l)
    lfc=np.log2(max(g.mean(),0.01)/max(l.mean(),0.01))
    res_list.append({"Gene":gene,"GBM_mean":g.mean(),"LGG_mean":l.mean(),"log2FC":lfc,"P":p})
    print(f"  {gene}: GBM={g.mean():.2f} LGG={l.mean():.2f} FC={lfc:.2f} P={p:.2e}")
pd.DataFrame(res_list).to_csv(OUT+"/cgga_gbm_vs_lgg.csv",index=False)
print("\n[3] Survival...")
surv=clin_idx[["OS","Censor"]].copy()
surv.columns=["time","event"]
surv["time"]=pd.to_numeric(surv["time"],errors="coerce")
surv["event"]=1-pd.to_numeric(surv["event"],errors="coerce")
surv=surv.dropna()
surv=surv[surv["time"]>0]
print(f"  N={len(surv)}")
fig,axes=plt.subplots(3,5,figsize=(20,12))
axes=axes.flatten()
cox_list=[]
for i,gene in enumerate(avail):
    if i>=15:break
    g=exp.loc[gene,surv.index];med=g.median()
    surv["_h"]=(g>med).astype(int)
    ax=axes[i]
    kmf=KaplanMeierFitter()
    kmf.fit(surv[surv["_h"]==1]["time"],surv[surv["_h"]==1]["event"],label="High")
    kmf.plot_survival_function(ax=ax,color="red",linewidth=1.5)
    kmf.fit(surv[surv["_h"]==0]["time"],surv[surv["_h"]==0]["event"],label="Low")
    kmf.plot_survival_function(ax=ax,color="blue",linewidth=1.5)
    lr=logrank_test(surv[surv["_h"]==1]["time"],surv[surv["_h"]==0]["time"],surv[surv["_h"]==1]["event"],surv[surv["_h"]==0]["event"])
    ax.set_title(f"{gene} (P={lr.p_value:.2e})",fontsize=9)
    ax.set_xlabel("Days");ax.set_ylabel("Survival")
    try:
        cph=CoxPHFitter()
        cph.fit(surv[["time","event","_h"]],duration_col="time",event_col="event",)
        hr=np.exp(cph.params_.iloc[0,0])
        ci_low=float(cph.summary["exp(coef) lower 95%"].iloc[0])`n    ci_high=float(cph.summary["exp(coef) upper 95%"].iloc[0])
        cox_list.append({"Gene":gene,"HR":hr,"CI_low":ci_low,"CI_high":ci_high,"P":cph.summary["p"].iloc[0]})
    except:pass
for j in range(len(avail),15):axes[j].set_visible(False)
plt.tight_layout()
plt.savefig(OUT+"/cgga_km_panel.png",dpi=200,bbox_inches="tight")
plt.close()
print(f"  KM saved")
if cox_list:
    pd.DataFrame(cox_list).to_csv(OUT+"/cgga_cox_results.csv",index=False)
    for r in cox_list:print(f"  {r['Gene']}: HR={r['HR']:.3f} P={r['P']:.2e}")
print("\nCGGA Validation Complete")

