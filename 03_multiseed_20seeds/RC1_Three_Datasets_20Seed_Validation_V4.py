"""RC1 original FAIR STRESS V3 replication. Python 3.10+. No writes to old project.
Run from D:\\Repeated C1 experimental with original ZIP beside this script.
Stops on reference or pairing discrepancies. Resume by running same command.
"""
import ast, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

HOME = Path(r'D:\Repeated C1 experimental').resolve()
OLD = Path(r'D:\BAPM_Research_Framework_RC').resolve()
ARCH = OLD / 'Copy of the Final File _BAPM_Research_Framework_RC'
SEEDS = list(range(42,233,10))
METHODS = ['baseline','pca','autoencoder','bapmr']
DATA = [('Edge-IIoTset','Edge-IIoTset','edge','edgeiiot','05_Edge_IIoTset'),('CICIoT2023','CICIOT2023','ciciot2023','ciciot2023','06_CICIoT2023'),('CIC-DDoS2019','CIC-DDoS2019','cicddos2019','cicddos2019','07_CIC_DDoS2019')]
TESTS = {'Clean','Stress_Mild','Stress_Moderate','Stress_Severe'}
METRICS = ['Accuracy','Precision','Recall','F1-score','FPR','ROC-AUC']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def safe(p):
    p=Path(p).resolve()
    if not p.is_relative_to(HOME) or p.is_relative_to(OLD): raise RuntimeError(f'Unsafe path: {p}')
    return p
def mkdir(p):
    p=safe(p); p.mkdir(parents=True,exist_ok=True); return p
def dump(p,x):
    p=safe(p); t=safe(p.with_suffix(p.suffix+'.tmp')); t.write_text(json.dumps(x,indent=2,default=str),encoding='utf-8'); t.replace(p)
def copy(src,dst):
    dst=safe(dst)
    if dst.exists():
        if sha(src)!=sha(dst): raise RuntimeError(f'Frozen copy mismatch: {dst}')
    else: shutil.copyfile(src,dst)
    return dst

def config(d,m):
    name,arch,pre,out,folder=d
    suffix='_CORRECTED' if pre=='cicddos2019' else '_FIXED'
    extra=('_v6' if pre=='ciciot2023' else '_v3' if pre=='cicddos2019' else '') if m=='bapmr' else ''
    code=f'{pre}_{m}{extra}_FAIR_STRESS_V3{suffix}.py'
    extra=('_v6' if pre=='ciciot2023' else '_v3') if m=='bapmr' else ''
    result=f'{out}_{m}{extra}_results_FAIR_STRESS_V3'+('_CORRECTED' if pre=='cicddos2019' else '')+'.csv'
    return code,result

# Inject observation only: capture exact split indices and raw stressed frames.
OBSERVE = '''
import hashlib as _hashlib, json as _json
_observations = {"split": [], "stress": []}
_original_split = train_test_split
def _observed_split(*a, **kw):
    r = _original_split(*a, **kw)
    _observations["split"].append([_hashlib.sha256(np.asarray(x, dtype=np.int64).tobytes()).hexdigest() for x in r[:2]])
    return r
train_test_split = _observed_split
_original_stress = STRESS_FUNCTION
def _observed_stress(*a, **kw):
    r = _original_stress(*a, **kw)
    x = r[0] if isinstance(r, tuple) else r
    _observations["stress"].append(_hashlib.sha256(pd.util.hash_pandas_object(x, index=True).values.tobytes()).hexdigest())
    return r
STRESS_FUNCTION = _observed_stress
'''
GUARD = '''
import sys as _sys, os as _os
from pathlib import Path as _GuardPath
_guard_root = _GuardPath(RUN_ROOT).resolve()
_guard_old = _GuardPath(OLD_ROOT).resolve()
def _guard(event, args):
    if event == 'open':
        p, mode, flags = args
        if isinstance(p, int): return
        if isinstance(flags,int) and flags & (_os.O_WRONLY|_os.O_RDWR|_os.O_CREAT|_os.O_TRUNC|_os.O_APPEND):
            if not _GuardPath(_os.fsdecode(p)).resolve().is_relative_to(_guard_root): raise PermissionError('Blocked external write: '+str(p))
    elif event in ('os.remove','os.rmdir','os.mkdir','os.rename','os.chmod','os.utime','os.link','os.symlink'):
        for p in args[:2] if event in ('os.rename','os.link','os.symlink') else args[:1]:
            if isinstance(p,(str,bytes,_os.PathLike)) and not _GuardPath(_os.fsdecode(p)).resolve().is_relative_to(_guard_root): raise PermissionError('Blocked external mutation: '+str(p))
_sys.addaudithook(_guard)
'''

def patch(raw, d,m,seed,run,inputs):
    tree=ast.parse(raw); changed=set(); rootname='ROOT' if d[2]=='cicddos2019' else 'FAIR_DIR'
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            k=n.targets[0].id
            if k in (rootname,'TRAIN_FILE','TEST_FILE','RANDOM_STATE'):
                val={rootname:str(run),'TRAIN_FILE':str(inputs[0]),'TEST_FILE':str(inputs[1]),'RANDOM_STATE':seed}[k]
                n.value=ast.Constant(val) if k=='RANDOM_STATE' else ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(val)],keywords=[])
                changed.add(k)
    if changed!={rootname,'TRAIN_FILE','TEST_FILE','RANDOM_STATE'}: raise RuntimeError('Unexpected source structure')
    if d[2]=='cicddos2019' and m=='baseline':
        class Replace(ast.NodeTransformer):
            def visit_Constant(self,n):
                return ast.copy_location(ast.Name(id='RANDOM_STATE',ctx=ast.Load()),n) if type(n.value)==int and n.value==42 else n
        for n in tree.body:
            if isinstance(n,ast.FunctionDef): Replace().visit(n)
    fn='stress' if d[2]=='cicddos2019' and m=='baseline' else 'stress_raw' if d[2]=='cicddos2019' else 'apply_fair_stress_v3'
    # Original main guard remains intact; observation written only after success.
    guards=[i for i,n in enumerate(tree.body) if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test)]
    if len(guards)!=1: raise RuntimeError('Unexpected main guard')
    if m=='autoencoder':
        main_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        main_node.body[0:0]=ast.parse('tf.keras.utils.set_random_seed(RANDOM_STATE)\ntf.config.experimental.enable_op_determinism()').body
    i=guards[0]; tree.body[i:i]=ast.parse(OBSERVE.replace('STRESS_FUNCTION',fn)).body
    tree.body.append(ast.parse('with open("pairing_observations.json", "w") as _f: _json.dump(_observations,_f)').body[0])
    # guard after imports to avoid third-party import cache writes; all experiment code guarded
    guard=GUARD.replace('RUN_ROOT',repr(str(HOME))).replace('OLD_ROOT',repr(str(OLD)))
    tree.body[0:0]=ast.parse(guard).body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'

def validate(p,seed):
    df=pd.read_csv(p)
    if len(df)!=4 or set(df.Test)!=TESTS or not (df.Random_state==seed).all(): raise RuntimeError(f'Invalid result: {p}')
    if not np.isfinite(df[METRICS].to_numpy(float)).all(): raise RuntimeError(f'Nonfinite metrics: {p}')
    return df


def expected_2019(seed, inputs, frozen):
    # Independently regenerate historical stress inputs, without model training.
    from sklearn.model_selection import train_test_split
    tr=pd.read_csv(inputs[0],low_memory=False); te=pd.read_csv(inputs[1],low_memory=False)
    lc=next(c for c in ['label','__fair_label__','Label'] if c in tr)
    y=tr.pop(lc).astype(int).to_numpy(); te.pop(lc)
    fi,vi=train_test_split(np.arange(len(tr)),test_size=.2,random_state=seed,stratify=y)
    fit=tr.iloc[fi].reset_index(drop=True)
    split=[[hashlib.sha256(np.asarray(x,dtype=np.int64).tobytes()).hexdigest() for x in (fi,vi)]]
    expected={}; frames={}
    for m,names in [('baseline',{'types','fit_prep','stress'}),('pca',{'classify_columns','fit_stress_state','stress_raw'})]:
        code=config(DATA[2],m)[0]; tree=ast.parse((frozen/code).read_text(encoding='utf-8-sig'))
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        if len(nodes)!=len(names): raise RuntimeError('Unexpected stress source')
        env={'np':np,'pd':pd}; exec(compile(ast.Module(body=nodes,type_ignores=[]),code,'exec'),env)
        types=env['types' if m=='baseline' else 'classify_columns'](fit)
        state=env['fit_prep' if m=='baseline' else 'fit_stress_state'](fit,*types)
        fn=env['stress' if m=='baseline' else 'stress_raw']; hashes=[]; frames[m]=[]
        for i,(sd,dr,cr) in enumerate([(.05,.02,.02),(.1,.05,.05),(.2,.1,.1)],1):
            x=fn(te,state,sd,dr,cr,seed+1000*i)[0]
            hashes.append(hashlib.sha256(pd.util.hash_pandas_object(x,index=True).values.tobytes()).hexdigest()); frames[m].append(x)
        expected[m]={'split':split,'stress':hashes}
    differences=[]
    for a,b in zip(frames['baseline'],frames['pca']):
        cols=[c for c in a if not a[c].equals(b[c])]
        if not set(cols)<= {'Flow_Bytes_s','Flow_Packets_s'}: raise RuntimeError(f'Unexpected historical stress differences: {cols}')
        differences.append(cols)
    expected['autoencoder']=expected['pca']; expected['bapmr']=expected['pca']
    return expected,differences

def main():
    if Path(__file__).resolve().parent!=HOME or HOME.is_relative_to(OLD): raise RuntimeError('Place script in designated new folder')
    audit=mkdir(HOME/'00_Provenance_and_Safety_Audit'); frozen=mkdir(HOME/'01_Frozen_Original_Codes'); refs=mkdir(HOME/'04_Seed42_Replication_Audit'); inp=mkdir(HOME/'02_Frozen_FAIR_Inputs'); generated=mkdir(HOME/'03_Isolated_Execution_Codes'); logs=mkdir(HOME/'11_Execution_Logs'); temp=mkdir(HOME/'_temp')
    archive=HOME/'RC1_Comparison_Codes.zip'; tracked={}; tasks={}
    with zipfile.ZipFile(archive) as z:
        for d in DATA:
            original=OLD/'07_Results'/d[0]/'Fair_Comparison'; local=mkdir(inp/d[0]); inputs=[]
            input_source=Path(r'D:\RC2_Adaptive_Decision_Framework\Fair_RC2\CICIoT2023\01_Input') if d[0]=='CICIoT2023' else original
            for role in ('train','test'):
                fn=f'{d[3]}_fair_{role}_prepared'+('_CORRECTED' if d[2]=='cicddos2019' else '')+'.csv'
                src=input_source/fn; tracked[str(src)]=sha(src); inputs.append(copy(src,local/fn))
            if d[0]=='CICIoT2023':
                pm=input_source/'ciciot2023_fair_preparation_manifest.json'
                tracked[str(pm)]=sha(pm); copy(pm,local/pm.name)
                meta=json.loads(pm.read_text(encoding='utf-8-sig'))
                expected={'random_state':42,'train_rows':63977,'test_rows':15995,'feature_count':40}
                if any(meta.get(k)!=v for k,v in expected.items()): raise RuntimeError('CICIoT2023 preparation manifest mismatch')
                for path,n,counts in zip(inputs,[63977,15995],[{0:1521,1:62456},{0:380,1:15615}]):
                    frame=pd.read_csv(path)
                    if frame.shape!=(n,41) or not any(frame[c].value_counts().to_dict()==counts for c in frame.columns): raise RuntimeError(f'CICIoT2023 input shape or label counts mismatch: {path}')
            for m in METHODS:
                code,result=config(d,m); raw=z.read(code); dst=safe(frozen/code)
                if dst.exists() and dst.read_bytes()!=raw: raise RuntimeError('Frozen code changed')
                if not dst.exists(): dst.write_bytes(raw)
                oldcode=OLD/'07_Results'/d[0]/'Fair_Comparison'/code
                if not oldcode.exists() or sha(oldcode)!=sha(dst): raise RuntimeError(f'Original code differs: {oldcode}')
                tracked[str(oldcode)]=sha(oldcode)
                src=original/result; tracked[str(src)]=sha(src); ref=copy(src,refs/result); validate(ref,42)
                other=OLD/'07_Results'/d[0]/'Fair_Comparison'/result
                if other.exists():
                    tracked[str(other)]=sha(other)
                    a=validate(other,42).set_index('Test').sort_index(); b=validate(ref,42).set_index('Test').sort_index()
                    if not np.allclose(a[METRICS],b[METRICS],rtol=0,atol=1e-10): raise RuntimeError(f'Reference versions disagree: {other}')
                tasks[d[0],m]=(d,code,result,inputs,ref)
    manifest={'seeds':SEEDS,'original_sha256':tracked,'zip_sha256':sha(archive),'runner_sha256':sha(Path(__file__)),'seed42_metric_tolerance':{'non_AE':1e-8,'AE':0.005},'stress_policy':'Original stress preserved; CIC-DDoS2019 verified against independently regenerated method-specific hashes; only documented two-column exception allowed','python':sys.version,'ciciot2023_input_provenance':'RC2 candidate copy; preparation metadata matches C1; historical byte identity not established; seed42 replication required'}
    manifest['AE_protocol']='V3 unified seed and deterministic ops; historical comparison descriptive; two independent seed42 runs required'
    mp=audit/'Run_Manifest_V4.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest: raise RuntimeError('Run manifest changed; no resume')
    dump(mp,manifest)
    def integrity():
        bad=[p for p,h in tracked.items() if sha(Path(p))!=h]; dump(audit/'Original_Integrity.json',{'unchanged':not bad,'changed':bad});
        if bad: raise RuntimeError('Original integrity failure')
    def execute(d,m,seed,repeat=False):
        _,code,result,inputs,ref=tasks[d[0],m]; run=mkdir(HOME/d[4]/m/(f'Seed_{seed}_Deterministic_V3'+('_Check2' if repeat else '') if m=='autoencoder' else f'Seed_{seed}')); done=run/'DONE.json'; p=run/result
        if done.exists():
            print(f'REUSE {d[0]} {m} seed={seed}'+(' check2' if repeat else ''),flush=True)
            record=json.loads(done.read_text());
            if any(sha(run/k)!=v for k,v in record.items()): raise RuntimeError(f'Completed output changed: {run}')
            return validate(p,seed),json.loads((run/'pairing_observations.json').read_text())
        if any(run.iterdir()):
            # Preserve partial attempt, never overwrite it.
            backup=safe(run.with_name(run.name+f'_incomplete_{time.time_ns()}')); run.rename(backup); mkdir(run)
        source=patch((frozen/code).read_text(encoding='utf-8-sig'),d,m,seed,run,inputs)
        script=safe(run/'execute.py'); script.write_text(source,encoding='utf-8'); compile(source,str(script),'exec')
        env=os.environ.copy(); env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED=str(seed),TEMP=str(temp),TMP=str(temp),TMPDIR=str(temp),KERAS_HOME=str(mkdir(temp/'keras')),MPLCONFIGDIR=str(mkdir(temp/'mpl')))
        print(f'RUN {d[0]} {m} seed={seed}',flush=True)
        with (run/'execution.log').open('wb') as f: subprocess.run([sys.executable,'-B',str(script)],cwd=run,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        df=validate(p,seed); obs=json.loads((run/'pairing_observations.json').read_text())
        if len(obs['split'])!=1 or len(obs['stress'])!=3: raise RuntimeError(f'Unexpected audit counts: {run}')
        if not list(run.glob('*manifest*.json')): raise RuntimeError('Missing original manifest')
        dump(done,{x.name:sha(x) for x in run.iterdir() if x.is_file() and x!=done}); return df,obs
    allrows=[]; rep=[]
    try:
        for seed in SEEDS:
            for d in DATA:
                pair=None
                expected=None
                if d[0]=='CIC-DDoS2019':
                    expected,differences=expected_2019(seed,tasks[d[0],'baseline'][3],frozen)
                    dump(audit/f'Historical_Stress_Expected_Seed_{seed}.json',{'seed':seed,'expected':expected,'different_columns':differences,'limitation':'PCA sensitivity at seed 42 only; not proof for all seeds or methods'})
                for m in METHODS:
                    df,obs=execute(d,m,seed)
                    if pair is None: pair=obs
                    mismatch = obs!=expected[m] if expected is not None else obs!=pair
                    if mismatch:
                        dump(audit/'Pairing_Failure_V4.json',{'dataset':d[0],'method':m,'seed':seed,'baseline':pair,'expected':expected[m] if expected is not None else pair,'observed':obs}); raise RuntimeError('Original split/stress pairing differs; review before continuing')
                    if seed==42:
                        ref=validate(tasks[d[0],m][-1],42).set_index('Test').sort_index(); new=df.set_index('Test').sort_index(); delta=(new[METRICS]-ref[METRICS]).abs(); tol=.005 if m=='autoencoder' else 1e-8
                        entry={'dataset':d[0],'method':m,'max_delta':float(delta.max().max()),'historical_match':bool((delta<=tol).all().all())}
                        if m=='autoencoder':
                            check,obs2=execute(d,m,seed,repeat=True)
                            check=check.set_index('Test').sort_index()
                            cols=METRICS+['Threshold','TN','FP','FN','TP']
                            deterministic=bool(np.array_equal(new[cols].to_numpy(),check[cols].to_numpy()) and obs==obs2)
                            entry.update(pass_=deterministic,deterministic_repeat=deterministic,criterion='V3 repeat equality; historical difference descriptive')
                            entry['pass']=deterministic
                        else: entry['pass']=entry['historical_match']
                        rep.append(entry); dump(refs/'Replication_Audit_V4.json',rep)
                        if not rep[-1]['pass']: raise RuntimeError('Seed 42 reference mismatch; review required')
                    allrows.append(df.assign(AuditDataset=d[0],AuditMethod=m,Seed=seed))
            integrity()
        combined=pd.concat(allrows,ignore_index=True)
        if len(combined)!=960 or combined.duplicated(['AuditDataset','AuditMethod','Seed','Test']).any(): raise RuntimeError('Incomplete or duplicate analysis records')
        summarize(combined)
    finally: integrity()

def summarize(df):
    out=mkdir(HOME/'08_Statistical_Analysis'); final=mkdir(HOME/'09_Final_Comparison_Tables'); evidence=mkdir(HOME/'12_Final_Evidence')
    df.to_csv(out/'All_Runs_Results.csv',index=False); rows=[]; tests=[]
    metrics=METRICS+[c for c in ['Threshold','Training_seconds','Representation_training_seconds','Features','TN','FP','FN','TP'] if c in df]
    for key,g in df.groupby(['AuditDataset','AuditMethod','Test']):
        for metric in metrics:
            x=g[metric].dropna().astype(float); n=len(x); sd=x.std(); half=stats.t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
            rows.append(dict(Dataset=key[0],Method=key[1],Test=key[2],Metric=metric,N=n,Mean=x.mean(),SD=sd,Min=x.min(),Max=x.max(),Median=x.median(),IQR=x.quantile(.75)-x.quantile(.25),CI_low=x.mean()-half,CI_high=x.mean()+half))
    for (ds,test),g in df.groupby(['AuditDataset','Test']):
        for metric in METRICS:
            p=g.pivot(index='Seed',columns='AuditMethod',values=metric)
            for m in METHODS[:-1]:
                delta=(p.bapmr-p[m]).to_numpy(); delta=-delta if metric=='FPR' else delta; nz=delta[delta!=0]; ranks=stats.rankdata(abs(nz)); effect=float(np.sum(np.sign(nz)*ranks)/sum(ranks)) if len(nz) else 0.; pv=float(stats.wilcoxon(delta).pvalue) if len(nz) else 1.
                tests.append(dict(Dataset=ds,Test=test,Metric=metric,Comparator=m,StressComparability='Historical method-specific stress; interpret with caution' if ds=='CIC-DDoS2019' and test!='Clean' and m=='baseline' else 'Matched stress or clean',P=pv,RankBiserial=effect,Win=int(sum(delta>0)),Tie=int(sum(delta==0)),Loss=int(sum(delta<0))))
    t=pd.DataFrame(tests); order=np.argsort(t.P.to_numpy()); adj=np.maximum.accumulate(t.P.to_numpy()[order]*(len(t)-np.arange(len(t)))); t['Holm_P']=1.; t.loc[order,'Holm_P']=np.minimum(adj,1)
    pd.DataFrame(rows).to_csv(out/'Mean_Std_Summary.csv',index=False); t.to_csv(out/'Statistical_Tests.csv',index=False); pd.DataFrame(rows).to_csv(final/'Final_Comparison.csv',index=False)
    with zipfile.ZipFile(evidence/'RC1_Final_Evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for folder in [out,final,HOME/'00_Provenance_and_Safety_Audit',HOME/'04_Seed42_Replication_Audit']:
            for p in folder.glob('*'):
                if p.is_file(): z.write(p,p.relative_to(HOME))
    print('COMPLETE: 240 analysis runs, 960 evaluation records; 3 additional AE determinism checks',flush=True)

if __name__=='__main__': main()
