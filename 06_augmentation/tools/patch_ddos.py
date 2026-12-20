import sys,re
src,dst=sys.argv[1],sys.argv[2]; aug="--aug" in sys.argv; fixstd="--fixstd" in sys.argv
s=open(src,encoding="utf-8").read()
s=re.sub(r'^ROOT\s*=\s*Path\((.|\n)*?\)\n','import os\nROOT=Path(os.environ["RUN_DIR"])\n',s,count=1,flags=re.M)
s=re.sub(r'^RANDOM_STATE\s*=\s*42\n','RANDOM_STATE=int(os.environ["SEED"])\n',s,count=1,flags=re.M)
if "bapmr" in src:
    # common, seed-independent stress realisation (same as baseline: 42+1000*i)
    assert s.count("seed=RANDOM_STATE + 1000 * level_idx")==1
    s=s.replace("seed=RANDOM_STATE + 1000 * level_idx","seed=42 + 1000 * level_idx")
else:
    n=s.count("random_state=42"); assert n==2,n
    s=s.replace("random_state=42","random_state=RANDOM_STATE")
    s=s.replace('"Random_state":42','"Random_state":RANDOM_STATE')
    if fixstd:
        old='s=pd.to_numeric(X[c],errors="coerce").fillna(p["med"][c])\n        sd=float(s.std(ddof=0))'
        assert s.count(old)==1
        s=s.replace(old,'s=pd.to_numeric(X[c],errors="coerce").dropna()\n        sd=float(s.std(ddof=0)) if len(s) else 1.')
    if aug:
        old="st=time.perf_counter(); model.fit(Af,yf)"
        assert s.count(old)==1
        new=('_lv=[k for k in LEVELS if k!="Clean" and k.replace("Stress_","") in os.environ.get("AUG_LEVELS","Mild,Moderate,Severe").split(",")]\n'
             '    _A=[Af]; _Y=[yf]\n'
             '    for _j,_k in enumerate(_lv):\n'
             '        _sd,_dr,_cr=LEVELS[_k]; _r,_=stress(Xf,p,_sd,_dr,_cr,900000+10*RANDOM_STATE+_j)\n'
             '        _A.append(transform(_r,p)); _Y.append(yf)\n'
             '    Af_aug=pd.concat(_A,ignore_index=True); yf_aug=np.concatenate(_Y)\n'
             '    st=time.perf_counter(); model.fit(Af_aug,yf_aug)')
        s=s.replace(old,new)
open(dst,"w",encoding="utf-8").write(s); print("ok",dst)
