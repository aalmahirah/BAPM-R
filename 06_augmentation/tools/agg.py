import sys, glob, os, pandas as pd, numpy as np
from scipy.stats import wilcoxon, t
D=sys.argv[1]
rows=[]
for f in glob.glob(f"{D}/runs/*/seed_*/*results*.csv"):
    m=f.split("/runs/")[1].split("/")[0]; s=int(f.split("seed_")[1].split("/")[0])
    if s==42 and m!="baseline_aug": pass
    d=pd.read_csv(f); d["M"]=m; d["seed"]=s; rows.append(d)
R=pd.concat(rows); R=R[R.seed.between(0,19)]
R.to_csv(f"{D}/all_runs.csv",index=False)
def ci(x):
    n=len(x); m=x.mean(); h=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan; return m,x.std(ddof=1),m-h,m+h
print(D, R.groupby("M").seed.nunique().to_dict())
for test in ["Clean","Stress_Mild","Stress_Moderate","Stress_Severe"]:
    S=R[R.Test==test]
    print("\n==",test)
    for m,g in S.groupby("M"):
        f=ci(g["F1-score"]); p=ci(g["FPR"])
        print(f"{m:18s} F1 {f[0]:.4f}±{f[1]:.4f}  FPR {p[0]:.4f}±{p[1]:.4f}  n={len(g)}")
S=R[R.Test=="Stress_Severe"].pivot(index="seed",columns="M",values=["F1-score","FPR"])
print("\nPaired vs bapmr (Severe):")
for m in [c for c in S["F1-score"].columns if c!="bapmr"]:
    for met in ["F1-score","FPR"]:
        x=(S[met][m]-S[met]["bapmr"]).dropna()
        try: p=wilcoxon(x).pvalue
        except Exception as e: p=np.nan
        print(f"  {m:18s} {met:8s} mean diff {x.mean():+.4f}  CI[{ci(x)[2]:+.4f},{ci(x)[3]:+.4f}]  wins {int((x>0).sum())}/{len(x)}  p={p:.2e}")
