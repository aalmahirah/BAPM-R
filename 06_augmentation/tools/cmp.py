import sys,pandas as pd,numpy as np
from scipy.stats import wilcoxon,t
R=pd.read_csv(f"{sys.argv[1]}/all_runs.csv"); a,b=sys.argv[2],sys.argv[3]
for test in ["Clean","Stress_Mild","Stress_Moderate","Stress_Severe"]:
    S=R[R.Test==test].pivot(index="seed",columns="M",values=["F1-score","FPR"])
    out=[]
    for met in ["F1-score","FPR"]:
        x=(S[met][a]-S[met][b]).dropna(); h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        try:p=wilcoxon(x).pvalue
        except: p=np.nan
        out.append(f"{met} {x.mean():+.4f} [{x.mean()-h:+.4f},{x.mean()+h:+.4f}] pos {int((x>0).sum())}/{len(x)} p={p:.1e}")
    print(f"{test:16s}", " | ".join(out))
