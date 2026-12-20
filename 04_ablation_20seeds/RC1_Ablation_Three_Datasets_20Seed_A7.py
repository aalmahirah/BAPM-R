"""Isolated historical Edge-IIoTset A0-A7 replication, Python 3.10+.
Run from the designated folder. No modification of earlier experiments.
"""
import ast, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile, runpy
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT=Path(__file__).resolve().parent / "Three_Dataset_Validation_A7"
PARENT=ROOT.parent.parent
OLD=Path(r'D:\BAPM_Research_Framework_RC')
SEEDS=list(range(42,233,10)); VARIANTS=[f'A{i}' for i in range(8)]
TESTS=['Clean','Stress_Mild','Stress_Moderate','Stress_Severe']
METRICS=['Accuracy','Precision','Recall','F1-score','FPR','ROC-AUC']
PREFIX='edgeiiot_bapmr_v3_'; SUFFIX='_FAIR_STRESS_V3'
RESULT=PREFIX+'results'+SUFFIX+'.csv'
FEATURE=PREFIX+'selected_features'+SUFFIX+'.csv'
EXPECTED=['5e4dbef163b30e19405e0eca008384956e75cc960d3f6e137ad867a4e22af10f','cac157037510c53d2f45fd752f66cc91fe15ceeb936145f58ba016263bdcea46']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def safe(p):
    p=Path(p).resolve()
    if not p.is_relative_to(ROOT): raise RuntimeError('Unsafe output: '+str(p))
    return p
def mkdir(p):
    p=safe(p); p.mkdir(parents=True,exist_ok=True); return p
def dump(p,obj):
    p=safe(p); t=safe(p.with_suffix(p.suffix+'.tmp')); t.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8'); t.replace(p)
def freeze(p,b):
    p=safe(p)
    if p.exists() and p.read_bytes()!=b: raise RuntimeError('Frozen file differs: '+str(p))
    if not p.exists(): p.write_bytes(b)
    return p
def validate(p,seed):
    d=pd.read_csv(p)
    if len(d)!=4 or set(d.Test)!=set(TESTS) or not (d.Random_state==seed).all() or not (d.Rows==15591).all() or not np.isfinite(d[METRICS].to_numpy()).all(): raise RuntimeError('Invalid results: '+str(p))
    return d

def build(raw,installer,variant,seed,run,inputs):
    tree=ast.parse(raw); changed=set()
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            k=n.targets[0].id
            if k in ('FAIR_DIR','TRAIN_FILE','TEST_FILE','RANDOM_STATE'):
                val={'FAIR_DIR':str(run),'TRAIN_FILE':str(inputs[0]),'TEST_FILE':str(inputs[1]),'RANDOM_STATE':seed}[k]
                n.value=ast.parse(repr(val) if k=='RANDOM_STATE' else 'Path('+repr(val)+')',mode='eval').body; changed.add(k)
    if len(changed)!=4: raise RuntimeError('Unexpected source assignments')
    guard=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))
    tree.body=tree.body[:guard]
    # Original ablation function, copied verbatim as AST, applied to module globals.
    if variant!='A7':
        tree.body.append(installer)
        tree.body.extend(ast.parse('import sys\ninstall_ablation(sys.modules[__name__], '+repr(variant)+')').body)
    tree.body.extend(ast.parse('''
import hashlib as _hashlib
_observations={'split': [], 'stress': []}
_original_split=train_test_split
def _observed_split(*a,**kw):
    r=_original_split(*a,**kw)
    _observations['split'].append([_hashlib.sha256(np.asarray(x,dtype=np.int64).tobytes()).hexdigest() for x in r[:2]])
    return r
train_test_split=_observed_split
_original_stress=apply_fair_stress_v3
def _observed_stress(*a,**kw):
    r=_original_stress(*a,**kw)
    x=r[0] if isinstance(r,tuple) else r
    _observations['stress'].append(_hashlib.sha256(pd.util.hash_pandas_object(x,index=True).values.tobytes()).hexdigest())
    return r
apply_fair_stress_v3=_observed_stress
main()
with open('pairing_observations.json','w') as f: json.dump(_observations,f)
''').body)
    protection='''
import sys as _sys, os as _os
from pathlib import Path as _Path
_allowed=_Path(__RUN_PATH__).resolve()
def _guard(event,args):
    if event=='open':
        p,mode,flags=args
        if not isinstance(p,int) and isinstance(flags,int) and flags & (_os.O_WRONLY|_os.O_RDWR|_os.O_CREAT|_os.O_TRUNC|_os.O_APPEND):
            if not _Path(_os.fsdecode(p)).resolve().is_relative_to(_allowed): raise PermissionError('External write: '+str(p))
    elif event in ('os.remove','os.rmdir','os.mkdir','os.rename','os.chmod','os.utime','os.link','os.symlink'):
        for p in args[:2] if event in ('os.rename','os.link','os.symlink') else args[:1]:
            if isinstance(p,(str,bytes,_os.PathLike)) and not _Path(_os.fsdecode(p)).resolve().is_relative_to(_allowed): raise PermissionError('External mutation: '+str(p))
_sys.addaudithook(_guard)
'''.replace('__RUN_PATH__',repr(str(run)))
    tree.body[0:0]=ast.parse(protection).body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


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
    guard=GUARD.replace('RUN_ROOT',repr(str(run))).replace('OLD_ROOT',repr(str(OLD)))
    tree.body[0:0]=ast.parse(guard).body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


def config(d,m):
    name,arch,pre,out,folder=d
    suffix='_CORRECTED' if pre=='cicddos2019' else '_FIXED'
    extra=('_v6' if pre=='ciciot2023' else '_v3' if pre=='cicddos2019' else '') if m=='bapmr' else ''
    code=f'{pre}_{m}{extra}_FAIR_STRESS_V3{suffix}.py'
    extra=('_v6' if pre=='ciciot2023' else '_v3') if m=='bapmr' else ''
    result=f'{out}_{m}{extra}_results_FAIR_STRESS_V3'+('_CORRECTED' if pre=='cicddos2019' else '')+'.csv'
    return code,result


DATA=[('Edge-IIoTset','Edge-IIoTset','edge','edgeiiot','05_Edge_IIoTset'),('CICIoT2023','CICIOT2023','ciciot2023','ciciot2023','06_CICIoT2023'),('CIC-DDoS2019','CIC-DDoS2019','cicddos2019','cicddos2019','07_CIC_DDoS2019')]
# A7 uses the historical Edge selector; extensions are new sensitivity experiments.
EXTENSION='''
def classify_feature_group(feat):
    fl = feat.lower()
    if fl.startswith('bapmr_sample_') or fl.startswith('bapmr_feature_'):
        return 'bapmr_stability'
    if fl.startswith('bapmr_'):
        return 'bapmr_derived'
    if fl.startswith('tcp') or 'tcp_' in fl:
        return 'tcp'
    if fl.startswith('udp') or 'udp_' in fl:
        return 'udp'
    if fl.startswith('mqtt') or 'mqtt_' in fl:
        return 'mqtt'
    if fl.startswith('dns') or 'dns_' in fl:
        return 'dns'
    if fl.startswith('icmp') or 'icmp_' in fl:
        return 'icmp'
    if fl.startswith('http') or 'http_' in fl:
        return 'http'
    if fl.startswith('arp') or 'arp_' in fl:
        return 'arp'
    return 'others'
def quota_select_features_v3(score_df, total_top_k=35, quotas=None):
    """A7: corrected quota-constrained selection.

    Reserve 4 stability and 9 derived features, then select
    protocol features using available quotas. Any remaining
    positions are filled by global RefinementScore ranking.
    """
    if total_top_k != 35:
        raise ValueError('A7 requires exactly 35 features.')
    targets = {'bapmr_stability': 4, 'bapmr_derived': 9, 'tcp': 5, 'mqtt': 4, 'dns': 4, 'http': 4, 'icmp': 1, 'arp': 3, 'udp': 1}
    selected = []
    selected_set = set()
    ranked = score_df.sort_values('RefinementScore', ascending=False, kind='stable')
    for group_name, target_count in targets.items():
        candidates = ranked.loc[ranked['FeatureGroup'] == group_name, 'Feature']
        added = 0
        for feature in candidates:
            if feature not in selected_set:
                selected.append(feature)
                selected_set.add(feature)
                added += 1
            if added >= target_count:
                break
    if len(selected) > total_top_k:
        raise RuntimeError('A7 quotas exceed the feature limit.')
    for feature in ranked['Feature']:
        if len(selected) >= total_top_k:
            break
        if feature not in selected_set:
            selected.append(feature)
            selected_set.add(feature)
    if len(selected) != total_top_k:
        raise RuntimeError('A7 could not select exactly 35 features.')
    return selected
def install_extension(m, variant, v6):
    if variant == 'A1':
        def no_derived(x): return x.copy(), []
        m.add_behavior_features = no_derived
    if variant == 'A2':
        name = 'compute_v5_stability' if v6 else 'stability_features'
        original = getattr(m, name)
        def no_sample(*a, **kw):
            sample, volatility = original(*a, **kw)
            return sample.iloc[:, :0].copy(), volatility
        setattr(m, name, no_sample)
        if v6: m.MIN_STABILITY_FEATURES = 0
    if variant in ('A3','A4','A6'):
        name = 'score_features_v5' if v6 else 'score_features'
        original_score = getattr(m, name)
        def rescored(*a, **kw):
            df = original_score(*a, **kw).copy()
            if variant == 'A3': df['RefinementScore'] -= (0.55 if v6 else 0.50)*df['Stability_norm']
            elif variant == 'A4': df['RefinementScore'] -= (0.35 if v6 else 0.40)*df['MI_norm']
            else: df['RefinementScore'] = df['MI_norm']
            return df.sort_values('RefinementScore',ascending=False,kind='stable').reset_index(drop=True)
        setattr(m,name,rescored)
    if variant == 'A7':
        def corrected(df):
            df = df.copy()
            df['FeatureGroup'] = df['Feature'].map(classify_feature_group)
            return quota_select_features_v3(df, total_top_k=m.TOP_K_FEATURES)
        setattr(m, 'quota_select_features_v5' if v6 else 'select_features', corrected)
    if variant in ('A5','A6'):
        def global_top(df): return df.head(m.TOP_K_FEATURES)['Feature'].tolist()
        setattr(m,'quota_select_features_v5' if v6 else 'select_features',global_top)
'''
def extension(raw,d,v,seed,run,inputs):
    src=patch(raw,d,'bapmr',seed,run,inputs)
    tree=ast.parse(src)
    i=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))
    tree.body[i:i]=ast.parse(EXTENSION+'\nimport sys\ninstall_extension(sys.modules[__name__],'+repr(v)+','+repr(d[2]=='ciciot2023')+')').body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'
def check_result(p,seed,n):
    df=pd.read_csv(p)
    if len(df)!=4 or set(df.Test)!=set(TESTS) or not (df.Random_state==seed).all() or not (df.Rows==n).all() or not np.isfinite(df[METRICS].to_numpy(float)).all(): raise RuntimeError('Invalid result '+str(p))
    return df

def main():
    if ROOT.parent.name!='14_Ablation_20Seed_Validation' or PARENT.name!='Repeated C1 experimental': raise RuntimeError('Wrong folder')
    audit=mkdir(ROOT/'00_Audit'); frozen=mkdir(ROOT/'01_Frozen'); runs=mkdir(ROOT/'02_Runs'); statsdir=mkdir(ROOT/'03_Statistics'); refs=mkdir(ROOT/'04_References'); evidence=mkdir(ROOT/'05_Evidence')
    archive=ROOT.parent/'RC1_ABLATION_REVIEW.zip'; comparison=PARENT/'RC1_Comparison_Codes.zip'; tracked={str(p):sha(p) for p in (archive,comparison)}
    prior_manifest=json.loads((PARENT/'00_Provenance_and_Safety_Audit'/'Run_Manifest_V4.json').read_text())
    prior_runner=PARENT/'RC1_Three_Datasets_20Seed_Validation_V4.py'
    if sha(prior_runner)!=prior_manifest['runner_sha256'] or sha(comparison)!=prior_manifest['zip_sha256']: raise RuntimeError('Previous provenance mismatch')
    tracked[str(prior_runner)]=sha(prior_runner)
    tasks=[]
    with zipfile.ZipFile(archive) as z, zipfile.ZipFile(comparison) as c:
        names={n.replace('\\','/'):n for n in z.namelist()}
        def get(s):
            a=[v for k,v in names.items() if k.endswith('/'+s)]
            if len(a)!=1: raise RuntimeError('Ambiguous '+s)
            return z.read(a[0])
        base=get('edge_bapmr_ablation_working_copy.py'); a7=get('edge_bapmr_A7_corrected.py'); runner=get('edge_bapmr_ablation_runner.py')
        installer=next(n for n in ast.parse(runner.decode('utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name=='install_ablation')
        for d,n in zip(DATA,[15591,15995,15999]):
            code,result=config(d,'bapmr'); raw=c.read(code); folder=mkdir(frozen/d[0]); freeze(folder/code,raw)
            oldcode=PARENT/'01_Frozen_Original_Codes'/code
            if sha(oldcode)!=hashlib.sha256(raw).hexdigest(): raise RuntimeError('Frozen code mismatch')
            tracked[str(oldcode)]=sha(oldcode)
            inputs=[]
            for role in ('train','test'):
                name=f'{d[3]}_fair_{role}_prepared'+('_CORRECTED' if d[2]=='cicddos2019' else '')+'.csv'
                src=PARENT/'02_Frozen_FAIR_Inputs'/d[0]/name
                original=(Path(r'D:\RC2_Adaptive_Decision_Framework\Fair_RC2\CICIoT2023\01_Input') if d[2]=='ciciot2023' else OLD/'07_Results'/d[0]/'Fair_Comparison')/name
                h=sha(src)
                if h!=prior_manifest['original_sha256'].get(str(original)) or sha(original)!=h: raise RuntimeError('Input provenance mismatch '+name)
                tracked[str(src)]=h; tracked[str(original)]=h; inputs.append(freeze(folder/name,src.read_bytes()))
            variants=VARIANTS
            for v in variants:
                ref=None
                if d[2]=='edge':
                    matches=[k for k in names if k.endswith('/'+result) and ('/Results/'+v+'_' in k if v!='A7' else '/A7_Corrected_Quotas/Results/' in k)]
                    if len(matches)!=1: raise RuntimeError('Historical reference missing '+v)
                    ref=freeze(mkdir(refs/d[0]/v)/result,z.read(names[matches[0]]))
                elif v=='A0':
                    src=PARENT/'04_Seed42_Replication_Audit'/result; tracked[str(src)]=sha(src); ref=freeze(mkdir(refs/d[0]/v)/result,src.read_bytes())
                tasks.append((d,n,v,raw,result,inputs,ref))
        freeze(frozen/'edge_ablation_base.py',base); freeze(frozen/'edge_ablation_A7.py',a7); freeze(frozen/'edge_ablation_installer.py',runner)
    manifest={'seeds':SEEDS,'tracked':tracked,'runner':sha(Path(__file__)),'A7':'Historical Edge A7; identical group classifier and quota selector extended to CICIoT2023 V5 core and CIC-DDoS2019 as a new quota sensitivity intervention; absent groups use global score fallback','CICIoT2023':'A1-A6 intervene on V5 core; V6 profile and interaction mechanisms retained and refitted','CI':'seed variability conditional on fixed locked test','runs':len(tasks)*len(SEEDS)}
    mp=audit/'Manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest: raise RuntimeError('Manifest changed')
    dump(mp,manifest)
    def integrity():
        bad=[p for p,h in tracked.items() if sha(Path(p))!=h]; dump(audit/'Integrity.json',{'unchanged':not bad,'changed':bad})
        if bad: raise RuntimeError('Integrity failure')
    rows=[]; rep=[]; features=[]
    try:
        for seed in SEEDS:
            pairs={}
            for d,n,v,raw,result,inputs,ref in tasks:
                run=mkdir(runs/d[0]/v/f'Seed_{seed}'); done=run/'DONE.json'
                source=build((a7 if v=='A7' else base).decode('utf-8-sig'),installer,v,seed,run,inputs) if d[2]=='edge' else extension(raw.decode('utf-8-sig'),d,v,seed,run,inputs)
                if done.exists():
                    if any(sha(run/k)!=h for k,h in json.loads(done.read_text()).items()) or (run/'execute.py').read_text()!=source: raise RuntimeError('Completed output changed')
                    print('RESUME',d[0],v,seed,flush=True)
                else:
                    if any(run.iterdir()): run.rename(safe(run.with_name(run.name+'_incomplete_'+str(time.time_ns())))); mkdir(run)
                    script=freeze(run/'execute.py',source.encode()); compile(source,str(script),'exec')
                    print('RUN',d[0],v,seed,flush=True)
                    env=os.environ.copy(); env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED=str(seed),TEMP=str(run),TMP=str(run),TMPDIR=str(run))
                    with (run/'execution.log').open('wb') as f: subprocess.run([sys.executable,'-B',str(script)],cwd=run,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
                df=check_result(run/result,seed,n); obs=json.loads((run/'pairing_observations.json').read_text())
                if len(obs['split'])!=1 or len(obs['stress'])!=3: raise RuntimeError('Incomplete pairing')
                if d[0] in pairs and pairs[d[0]]!=obs: raise RuntimeError('Pairing mismatch '+d[0]+' '+v)
                pairs[d[0]]=obs
                if seed==42 and ref:
                    cols=METRICS+['Threshold','TN','FP','FN','TP','Features']; delta=float((df.set_index('Test')[cols]-check_result(ref,42,n).set_index('Test')[cols]).abs().max().max()); rep.append(dict(Dataset=d[0],Variant=v,MaxDelta=delta,Passed=delta<=1e-8)); dump(audit/'Replication.json',rep)
                    if delta>1e-8: raise RuntimeError('Historical replication failed '+d[0]+' '+v)
                selected=list(run.glob('*selected_features*.csv'))
                if len(selected)!=1: raise RuntimeError('Missing feature evidence')
                ft=pd.read_csv(selected[0]);
                if len(ft)!=35 or ft.Feature.nunique()!=35: raise RuntimeError('Core feature budget mismatch')
                if not done.exists(): dump(done,{p.name:sha(p) for p in run.iterdir() if p.is_file() and p!=done})
                rows.append(df.assign(Dataset=d[0],Variant=v,Seed=seed)); features.append(ft.assign(Dataset=d[0],Variant=v,Seed=seed))
            integrity()
        df=pd.concat(rows,ignore_index=True); ft=pd.concat(features,ignore_index=True)
        if len(df)!=len(tasks)*20*4 or df.duplicated(['Dataset','Variant','Seed','Test']).any(): raise RuntimeError('Incomplete results')
        df.to_csv(statsdir/'All_Runs_Results.csv',index=False); ft.to_csv(statsdir/'Selected_Features.csv',index=False)
        summary=[]; tests=[]
        for (dataset,v,t),g in df.groupby(['Dataset','Variant','Test']):
            for m in METRICS+['Threshold','Training_seconds','TN','FP','FN','TP','Features']:
                if m not in g: continue
                x=g[m]; sd=x.std(); half=stats.t.ppf(.975,19)*sd/np.sqrt(20); summary.append(dict(Dataset=dataset,Variant=v,Test=t,Metric=m,N=20,Mean=x.mean(),SD=sd,Min=x.min(),Max=x.max(),Median=x.median(),IQR=x.quantile(.75)-x.quantile(.25),CI_low=x.mean()-half,CI_high=x.mean()+half))
        for (dataset,t),g in df.groupby(['Dataset','Test']):
            for m in METRICS:
                p=g.pivot(index='Seed',columns='Variant',values=m); family=[]
                for v in sorted(set(p.columns)-{'A0'}):
                    delta=(p.A0-p[v]).to_numpy(); delta=-delta if m=='FPR' else delta; nz=delta[delta!=0]; ranks=stats.rankdata(abs(nz)); half=stats.t.ppf(.975,19)*delta.std(ddof=1)/np.sqrt(20)
                    family.append(dict(Dataset=dataset,Test=t,Metric=m,Comparator=v,N=20,MeanDelta=delta.mean(),CI_low=delta.mean()-half,CI_high=delta.mean()+half,P=float(stats.wilcoxon(delta).pvalue) if len(nz) else 1.,RankBiserial=float(np.sum(np.sign(nz)*ranks)/sum(ranks)) if len(nz) else 0.,Win=int(sum(delta>0)),Tie=int(sum(delta==0)),Loss=int(sum(delta<0))))
                last=0
                for i,r in enumerate(sorted(family,key=lambda x:x['P'])): last=max(last,min(1,(len(family)-i)*r['P'])); r['Holm_P']=last; r['Significant']=last<.05
                tests.extend(family)
        s=pd.DataFrame(summary); s.to_csv(statsdir/'Mean_SD_CI.csv',index=False); pd.DataFrame(tests).to_csv(statsdir/'Paired_Tests.csv',index=False); ft.groupby(['Dataset','Variant','Feature']).Seed.nunique().rename('Selection_Count').reset_index().to_csv(statsdir/'Feature_Stability.csv',index=False)
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        for dataset in df.Dataset.unique():
            for m in ['F1-score','FPR','ROC-AUC']:
                q=s[(s.Dataset==dataset)&(s.Metric==m)&(s.Test=='Stress_Severe')].sort_values('Variant'); fig,ax=plt.subplots(); ax.errorbar(q.Variant,q.Mean,yerr=q.CI_high-q.Mean,fmt='o',capsize=4); ax.set_title(dataset+' Severe stress'); ax.set_ylabel(m); fig.tight_layout(); fig.savefig(statsdir/(dataset+'_'+m+'.png'),dpi=180); plt.close(fig)
        integrity()
        with zipfile.ZipFile(evidence/'Final_Evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
            for folder in (audit,statsdir,refs):
                for p in folder.rglob('*'):
                    if p.is_file(): z.write(p,p.relative_to(ROOT))
        print('COMPLETE:',len(tasks)*20,'runs;',len(df),'records',flush=True)
    finally: integrity()
if __name__=='__main__': main()
