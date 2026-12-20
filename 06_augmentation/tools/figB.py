import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import t
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","DejaVu Serif"],"font.size":8,"axes.linewidth":0.6})
meth=[("baseline","Baseline","#257de0","o"),("bapmr","BAPM-R","#f47230","s"),("baseline_aug","Baseline+Aug","#00b894","^"),
      ("baseline_auggauss","Baseline+Aug-G","#f2a600","D"),("baseline_augswap","Baseline+Aug-S","#008a17","P"),("bapmr_aug","BAPM-R+Aug","#ee7fac","v")]
ds=[("edge","Edge-IIoTset"),("ciciot","CICIoT2023"),("ddos","CIC-DDoS2019")]
R={d:pd.read_csv(f"/home/claude/exp/{d}/all_runs.csv") for d,_ in ds}
fig,axes=plt.subplots(2,1,figsize=(3.5,3.15),sharex=True)
for ax,met,lab in [(axes[0],"F1-score","Severe F1-score"),(axes[1],"FPR","Severe FPR")]:
    for k,(m,name,c,mk) in enumerate(meth):
        xs,ys,es=[],[],[]
        for i,(d,_) in enumerate(ds):
            v=R[d][(R[d].M==m)&(R[d].Test=="Stress_Severe")&R[d].seed.between(0,19)][met]
            xs.append(i+(k-2.5)*0.13); ys.append(v.mean()); es.append(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
        ax.errorbar(xs,ys,yerr=es,fmt=mk,color=c,mec="#191919",mew=0.5,ms=5,elinewidth=0.9,capsize=1.5,label=name,zorder=3)
    ax.set_ylabel(lab); ax.grid(axis="y",color="#dddddd",lw=0.5); ax.set_axisbelow(True)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for i in (0.5,1.5): ax.axvline(i,color="#cccccc",lw=0.5)
axes[0].set_ylim(0.82,1.005)
axes[1].set_ylim(-0.01,0.36)
axes[1].set_xticks(range(3)); axes[1].set_xticklabels([n for _,n in ds])
axes[0].legend(ncol=3,fontsize=6.5,frameon=False,loc="lower center",bbox_to_anchor=(0.5,1.0),handletextpad=0.3,columnspacing=0.8)
fig.tight_layout(h_pad=0.6)
fig.savefig("fig_augmentation.pdf"); fig.savefig("fig_augmentation.png",dpi=220)
