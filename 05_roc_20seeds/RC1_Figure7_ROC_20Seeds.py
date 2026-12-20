"""Run beside V4 in D:\\Repeated C1 experimental. Writes only to 15_ROC_20Seed_Analysis."""
import ast, os, sys, json, subprocess, importlib.util, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_curve, roc_auc_score

HOME=Path(__file__).resolve().parent
OUT=HOME/'15_ROC_20Seed_Analysis'
V4=HOME/'RC1_Three_Datasets_20Seed_Validation_V4.py'
if not V4.exists():
    raise SystemExit('Place beside original V4 runner (exact filename).')
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('v4',V4); v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
assert HOME==v.HOME and not OUT.is_relative_to(v.OLD)
OUT.mkdir(exist_ok=True)
manifest=json.loads((HOME/'00_Provenance_and_Safety_Audit/Run_Manifest_V4.json').read_text())
assert v.sha(V4)==manifest['runner_sha256'], 'V4 runner hash mismatch'
assert v.sha(HOME/'RC1_Comparison_Codes.zip')==manifest['zip_sha256']
reference=pd.read_csv(HOME/'08_Statistical_Analysis/All_Runs_Results.csv')
conditions=['Clean','Stress_Mild','Stress_Moderate','Stress_Severe']
cols=v.METRICS+['Threshold','TN','FP','FN','TP']
assert len(reference)==960

def capture(source):
    tree=ast.parse(source)
    count=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('metrics','calculate_metrics') and node.args and isinstance(node.args[0],ast.Name) and node.args[0].id in ('y_test','yte'):
            node.func=ast.Name(id='_roc_capture',ctx=ast.Load()); node.args.insert(0,ast.Name(id='metrics' if any(isinstance(n,ast.FunctionDef) and n.name=='metrics' for n in tree.body) else 'calculate_metrics',ctx=ast.Load())); count+=1
    assert count in (1,2), 'Unexpected evaluation calls'
    idx=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))
    tree.body[idx:idx]=ast.parse('''_roc_counter=0
def _roc_capture(fn,y,p,threshold):
    global _roc_counter
    np.savez_compressed('roc_%d.npz'%_roc_counter,y=np.asarray(y),p=np.asarray(p))
    _roc_counter+=1
    return fn(y,p,threshold)
''').body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'

def check(run,d,m,seed,result,old):
    df=v.validate(run/result,seed).set_index('Test').loc[conditions]
    ref=reference[(reference.AuditDataset==d[0])&(reference.AuditMethod==m)&(reference.Seed==seed)].set_index('Test').loc[conditions]
    assert np.allclose(df[cols],ref[cols],atol=1e-8,rtol=0), 'Historical metric mismatch'
    assert json.loads((run/'pairing_observations.json').read_text())==json.loads((old/'pairing_observations.json').read_text()), 'Split/stress mismatch'
    assert len(list(run.glob('roc_*.npz')))==4
    for i,c in enumerate(conditions):
        with np.load(run/f'roc_{i}.npz') as a:
            y,p=a['y'],a['p']; assert len(y)==len(p) and set(np.unique(y))=={0,1}
            assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
            assert abs(roc_auc_score(y,p)-ref.loc[c,'ROC-AUC'])<1e-8, 'ROC-AUC mismatch'
            pred=p>=ref.loc[c,'Threshold']; cm=[sum((y==0)&~pred),sum((y==0)&pred),sum((y==1)&~pred),sum((y==1)&pred)]
            assert np.array_equal(cm,ref.loc[c,['TN','FP','FN','TP']].to_numpy()), 'Confusion matrix mismatch'
    return df

def main():
    grid=np.linspace(0,1,1001); curves={}; records=[]
    for seed in v.SEEDS:
        for d in v.DATA:
            for m in ('baseline','bapmr'):
                code,result=v.config(d,m); old=HOME/d[4]/m/f'Seed_{seed}'
                done=json.loads((old/'DONE.json').read_text()); assert all(v.sha(old/k)==h for k,h in done.items()), 'Original run modified'
                run=OUT/d[0]/m/f'Seed_{seed}'; run.mkdir(parents=True,exist_ok=True)
                if not (run/'VERIFIED.json').exists():
                    # Use exact previously executed code; redirect only its output directory and guard.
                    source=(old/'execute.py').read_text(encoding='utf-8')
                    tree=ast.parse(source)
                    for n in ast.walk(tree):
                        if isinstance(n,ast.Constant) and isinstance(n.value,str):
                            if n.value==str(old): n.value=str(run)
                            elif n.value==str(HOME): n.value=str(OUT)
                    source=capture(ast.unparse(tree)); script=run/'execute_roc.py'; script.write_text(source,encoding='utf-8')
                    temp=OUT/'temp'; temp.mkdir(exist_ok=True)
                    env=os.environ.copy(); env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED=str(seed),TEMP=str(temp),TMP=str(temp),TMPDIR=str(temp),MPLCONFIGDIR=str(temp))
                    print('RUN',d[0],m,seed,flush=True)
                    with (run/'execution.log').open('wb') as f: subprocess.run([sys.executable,'-B',str(script)],cwd=run,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
                    check(run,d,m,seed,result,old)
                    (run/'VERIFIED.json').write_text(json.dumps({p.name:v.sha(p) for p in run.iterdir() if p.is_file()}))
                else:
                    assert all(v.sha(run/k)==h for k,h in json.loads((run/'VERIFIED.json').read_text()).items())
                    check(run,d,m,seed,result,old)
                for i,c in enumerate(conditions):
                    with np.load(run/f'roc_{i}.npz') as a:
                        fpr,tpr,_=roc_curve(a['y'],a['p']); auc=roc_auc_score(a['y'],a['p'])
                        curves.setdefault((d[0],m,c),[]).append(np.interp(grid,fpr,tpr)); records.append([d[0],m,seed,c,auc])
    assert len(records)==480
    pd.DataFrame(records,columns=['Dataset','Method','Seed','Condition','AUC']).to_csv(OUT/'ROC_AUC_Per_Seed.csv',index=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(10,12),sharex=True,sharey=True); rows=[]
    for i,d in enumerate(v.DATA):
        for j,m in enumerate(('baseline','bapmr')):
            ax=axes[i,j]; ax.plot([0,1],[0,1],'--',color='gray',lw=.7)
            for c,color in zip(conditions,['#16845b','#3478c5','#dc922e','#c74b48']):
                a=np.array(curves[d[0],m,c]); mean=a.mean(0); half=t.ppf(.975,19)*a.std(0,ddof=1)/np.sqrt(20); lo=np.clip(mean-half,0,1); hi=np.clip(mean+half,0,1)
                aucs=[r[4] for r in records if r[0]==d[0] and r[1]==m and r[3]==c]
                ax.plot(grid,mean,color=color,label=f'{c.replace("Stress_","")} ({np.mean(aucs):.4f})'); ax.fill_between(grid,lo,hi,color=color,alpha=.13)
                rows.extend(zip([d[0]]*len(grid),[m]*len(grid),[c]*len(grid),grid,mean,lo,hi))
            ax.set(title=f'({chr(97+i*2+j)}) {d[0]} — {"Baseline" if j==0 else "BAPM-R"}',xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1.01)); ax.legend(loc='lower right',fontsize=8); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(OUT/'fig7_roc_20seeds.pdf'); fig.savefig(OUT/'fig7_roc_20seeds.png',dpi=300); plt.close(fig)
    pd.DataFrame(rows,columns=['Dataset','Method','Condition','FPR','Mean_TPR','CI_low','CI_high']).to_csv(OUT/'Mean_ROC_Pointwise_CI.csv',index=False)
    print('COMPLETE: 120 verified runs, 480 ROC curves, 24 mean curves',flush=True)
if __name__=='__main__': main()
