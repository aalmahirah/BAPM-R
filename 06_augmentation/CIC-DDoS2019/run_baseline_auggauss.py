# -*- coding: utf-8 -*-
import json, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

import os
ROOT=Path(os.environ["RUN_DIR"])
TRAIN_FILE=ROOT/"cicddos2019_fair_train_prepared_CORRECTED.csv"
TEST_FILE=ROOT/"cicddos2019_fair_test_prepared_CORRECTED.csv"
RANDOM_STATE=int(os.environ["SEED"])
VAL_SIZE=.20
THRESHOLDS=np.round(np.arange(.05,.951,.05),2)
LEVELS={
"Clean":(np.nan,np.nan,np.nan),
"Stress_Mild":(.05,.02,.02),
"Stress_Moderate":(.10,.05,.05),
"Stress_Severe":(.20,.10,.10)}

def label_col(df):
    for c in ["label","__fair_label__","Label"]:
        if c in df: return c
    raise ValueError("Label column not found")

def load():
    tr=pd.read_csv(TRAIN_FILE,low_memory=False); te=pd.read_csv(TEST_FILE,low_memory=False)
    lc=label_col(tr)
    if label_col(te)!=lc: raise ValueError("Train/Test labels differ")
    ytr=tr.pop(lc).astype(int).to_numpy(); yte=te.pop(lc).astype(int).to_numpy()
    if list(tr.columns)!=list(te.columns): raise ValueError("Train/Test columns differ")
    return tr,ytr,te,yte,lc

def types(X):
    nums=X.select_dtypes(include=[np.number]).columns.tolist()
    cats=[c for c in X.columns if c not in nums]
    cont=[]; disc=[]
    for c in nums:
        s=pd.to_numeric(X[c],errors="coerce").dropna()
        if not len(s): disc.append(c); continue
        a=s.to_numpy(float)
        integer_like=np.all(np.isclose(a,np.round(a),rtol=0,atol=1e-9))
        if integer_like and s.nunique()<=max(256,int(.02*len(s))): disc.append(c)
        else: cont.append(c)
    return cont,disc,cats

def fit_prep(X,cont,disc,cats):
    p={"cont":cont,"disc":disc,"cats":cats,"med":{},"std":{},"mode":{},"maps":{}}
    for c in cont+disc:
        s=pd.to_numeric(X[c],errors="coerce")
        p["med"][c]=float(s.median()) if s.notna().any() else 0.
    for c in cont:
        s=pd.to_numeric(X[c],errors="coerce").dropna()
        sd=float(s.std(ddof=0)) if len(s) else 1.; p["std"][c]=sd if np.isfinite(sd) and sd>0 else 1.
    for c in cats:
        s=X[c].astype("string"); m=s.mode(dropna=True)
        fill=str(m.iloc[0]) if len(m) else "__MISSING__"; p["mode"][c]=fill
        vals=s.fillna(fill).astype(str).value_counts().index.tolist()
        p["maps"][c]={v:i for i,v in enumerate(vals)}
    return p

def transform(X,p):
    Z=pd.DataFrame(index=X.index)
    for c in p["cont"]+p["disc"]:
        Z[c]=pd.to_numeric(X[c],errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(p["med"][c]).astype(float)
    for c in p["cats"]:
        s=X[c].astype("string").fillna(p["mode"][c]).astype(str)
        Z[c]=s.map(p["maps"][c]).fillna(-1).astype(float)
    return Z[X.columns]

def stress(X,p,std,dr,cr,seed):
    Z=X.copy(deep=True); rng=np.random.default_rng(seed); audit=[]
    for c in p["cont"]:
        s=pd.to_numeric(Z[c],errors="coerce"); ok=s.notna().to_numpy(); a=s.to_numpy(float)
        if ok.any(): a[ok]+=rng.normal(0,std*p["std"][c],ok.sum())
        Z[c]=a; audit.append((c,"continuous",std,int(ok.sum())))
    for c in p["disc"]:
        s=pd.to_numeric(Z[c],errors="coerce"); idx=np.flatnonzero(s.notna().to_numpy()); n=round(dr*len(idx))
        if n:
            chosen=rng.choice(idx,n,replace=False); pool=s.dropna().to_numpy(); a=s.to_numpy(float)
            a[chosen]=rng.choice(pool,n,replace=True); Z[c]=a
        audit.append((c,"discrete_numeric",dr,int(n)))
    for c in p["cats"]:
        s=Z[c].astype("string"); idx=np.flatnonzero(s.notna().to_numpy()); n=round(cr*len(idx))
        if n:
            chosen=rng.choice(idx,n,replace=False); pool=s.dropna().astype(str).to_numpy(); a=s.astype(object).to_numpy()
            a[chosen]=rng.choice(pool,n,replace=True); Z[c]=a
        audit.append((c,"categorical",cr,int(n)))
    return Z,audit

def metrics(y,prob,t):
    pred=(prob>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,pred),Precision=precision_score(y,pred,zero_division=0),
                Recall=recall_score(y,pred,zero_division=0),**{"F1-score":f1_score(y,pred,zero_division=0)},
                FPR=fp/(fp+tn) if fp+tn else 0.,**{"ROC-AUC":roc_auc_score(y,prob)},
                TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

def main():
    print("="*88); print("CIC-DDoS2019 — BASELINE + LIGHTGBM — FAIR STRESS V3 — CORRECTED DATA"); print("="*88)
    Xtr,ytr,Xte,yte,lc=load()
    print("Common FAIR Train:",Xtr.shape); print("Locked FAIR Test :",Xte.shape)
    fi,vi=train_test_split(np.arange(len(Xtr)),test_size=VAL_SIZE,random_state=RANDOM_STATE,stratify=ytr)
    Xf=Xtr.iloc[fi].reset_index(drop=True); yf=ytr[fi]; Xv=Xtr.iloc[vi].reset_index(drop=True); yv=ytr[vi]
    print("Fit        :",Xf.shape); print("Validation :",Xv.shape)
    cont,disc,cats=types(Xf)
    print("[INFO] FAIR STRESS V3 continuous features :",len(cont))
    print("[INFO] FAIR STRESS V3 discrete numeric    :",len(disc))
    print("[INFO] FAIR STRESS V3 categorical         :",len(cats))
    p=fit_prep(Xf,cont,disc,cats); Af=transform(Xf,p); Av=transform(Xv,p)
    model=LGBMClassifier(objective="binary",n_estimators=300,learning_rate=.05,num_leaves=31,
                         subsample=1.,colsample_bytree=1.,random_state=RANDOM_STATE,n_jobs=-1,verbosity=-1)
    print("\n[INFO] Training CIC-DDoS2019 FAIR baseline LightGBM...")
    _lv=[k for k in LEVELS if k!="Clean" and k.replace("Stress_","") in os.environ.get("AUG_LEVELS","Mild,Moderate,Severe").split(",")]
    _A=[Af]; _Y=[yf]
    for _j,_k in enumerate(_lv):
        _sd,_dr,_cr=LEVELS[_k]; _dr,_cr=(0.0,0.0) if os.environ.get("AUG_MODE")=="gauss" else (_dr,_cr); _r,_=stress(Xf,p,_sd,_dr,_cr,900000+10*RANDOM_STATE+_j)
        _A.append(transform(_r,p)); _Y.append(yf)
    Af_aug=pd.concat(_A,ignore_index=True); yf_aug=np.concatenate(_Y)
    st=time.perf_counter(); model.fit(Af_aug,yf_aug); secs=time.perf_counter()-st
    pv=model.predict_proba(Av)[:,1]
    tt=[]
    for t in THRESHOLDS: tt.append({"Threshold":float(t),**metrics(yv,pv,float(t))})
    tdf=pd.DataFrame(tt)
    tdf["Distance_to_0_50"] = (tdf["Threshold"] - 0.50).abs()
    best = tdf.sort_values(
        ["F1-score", "FPR", "Recall", "Accuracy", "Distance_to_0_50"],
        ascending=[False, True, False, False, True]
    ).iloc[0]
    threshold=float(best.Threshold); print(f"[INFO] Selected validation threshold: {threshold:.2f}")
    tdf.to_csv(ROOT/"cicddos2019_baseline_threshold_tuning_FAIR_STRESS_V3_CORRECTED.csv",index=False)
    pd.DataFrame({"Feature":Af.columns,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False).to_csv(
        ROOT/"cicddos2019_baseline_feature_importance_FAIR_STRESS_V3_CORRECTED.csv",index=False)
    rows=[]; audits=[]
    for i,(name,(sd,dr,cr)) in enumerate(LEVELS.items()):
        if name=="Clean": raw=Xte.copy(); au=[]
        else: raw,au=stress(Xte,p,sd,dr,cr,42+1000*i)
        prob=model.predict_proba(transform(raw,p))[:,1]
        rows.append({"Dataset":"CIC-DDoS2019","Method":"Baseline + LightGBM","Test":name,
                     "Mode":"fair_stress_v3_binary_tuned","Threshold":threshold,**metrics(yte,prob,threshold),
                     "Training_seconds":secs,"Rows":len(Xte),"Features":Af.shape[1],"Random_state":RANDOM_STATE,
                     "Continuous_std":sd,"Discrete_corruption_rate":dr,"Categorical_corruption_rate":cr})
        audits += [{"Test":name,"Feature":a[0],"Type":a[1],"Rate_or_std":a[2],"Affected_rows":a[3]} for a in au]
    res=pd.DataFrame(rows); res.to_csv(ROOT/"cicddos2019_baseline_results_FAIR_STRESS_V3_CORRECTED.csv",index=False)
    pd.DataFrame(audits).to_csv(ROOT/"cicddos2019_baseline_stress_audit_FAIR_STRESS_V3_CORRECTED.csv",index=False)
    manifest={"dataset":"CIC-DDoS2019","method":"Baseline + LightGBM","protocol":"FAIR STRESS V3 FIXED — CORRECTED DATA",
              "fair_train_file":str(TRAIN_FILE),"fair_test_file":str(TEST_FILE),"label_column":lc,
              "common_train_shape":list(Xtr.shape),"locked_test_shape":list(Xte.shape),
              "fit_shape":list(Xf.shape),"validation_shape":list(Xv.shape),"random_state":42,
              "validation_size":VAL_SIZE,"selected_threshold":threshold,
              "continuous_features":cont,"discrete_numeric_features":disc,"categorical_features":cats,
              "test_labels_used_for_threshold_selection":False,"stress_applied_to":"Locked FAIR Test only",
              "preprocessor_fitted_on":"FIT only"}
    with open(ROOT/"cicddos2019_baseline_manifest_FAIR_STRESS_V3_CORRECTED.json","w",encoding="utf-8") as f: json.dump(manifest,f,indent=2)
    print("\n"+"="*88); print("CIC-DDoS2019 FAIR BASELINE COMPLETE"); print("="*88); print(res.to_string(index=False))

if __name__=="__main__": main()
