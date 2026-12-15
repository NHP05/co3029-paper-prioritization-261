from concurrent.futures import ThreadPoolExecutor
import itertools
import numpy as np
import pandas as pd
import json
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from src.session24.decision import metrics,value
from src.session23.decision import samples
from .pipeline import (ROOT,SUMMARY,PRED,LOCK,GAMMA,ALPHA,align,offsets,select,audit,
                       archives,digest,serialize,replay,VENUES)
from .data import historical,load,scores,META

def boundary(ids,pr,refs):
    m=pr>0
    a,b=[refs[k]>0 for k in ['S23','S16H']]
    return dict(flips={k:int(((v>0)!=m).sum()) for k,v in refs.items()},
        broke_both_drop=ids[m&~a&~b].tolist(),broke_both_keep=ids[~m&a&b].tolist())

def sweep(z,x,idx):
    y=z['y_ge']
    oof=x[:-596]
    test=x[-596:]
    common=scores(oof,y)
    p,g=oof[:,:2].T
    half=idx.reshape(-1,298)
    ix=np.take_along_axis(half,np.argsort(-(p*g)[half],axis=1,kind='stable'),axis=1).reshape(-1,596)
    zero=z['force_zero_ge'][ix]
    truth=y[ix].reshape(-1,298)
    ds=offsets(test[:,0],z['venue_test'],z['targets'],z['overall'])
    gates={a:align(test,z,a,ds) for a in ALPHA}
    rows=[]
    for gamma in GAMMA:
        u=np.where(zero,-np.inf,(p*(g+gamma))[ix])
        order=np.argsort(np.argsort(-u,axis=1,kind='stable'),axis=1)
        for k in range(325,332):
            cv=metrics(order<k,truth)
            for alpha,(gate,d) in gates.items():
                pr=select(test,z,gate,gamma,k)
                check=audit(z,pr,d)
                r=dict(**common,**cv,k=k,gamma=gamma,alpha=alpha,audit=check,drift=d)
                r.update(score=value(r),passed=bool(check['passed'] and r['auc']>=.832 and r['cal_ll']<=1.128 and r['mean']>=.629))
                rows.append(r)
    return rows

def key(r):
    return r['passed'],r['audit']['passed'],r['score'],-r['audit']['max_drift']

def main():
    z=load()
    provenance,pairs=historical(z)
    assert all(d['archive_sha']==d['replay_sha'] for d in provenance.values())
    refs=archives(z['test_ids'])
    x=dict(np.load(ROOT/'fusion.npz'))
    folds=json.loads((ROOT/'folds.json').read_bytes())
    idx=samples(len(z['y_ge']),1000)
    with threadpool_limits(1),ThreadPoolExecutor(5) as pool:
        results=dict(zip(x,pool.map(lambda k:sweep(z,x[k],idx),x)))
    grid=[]
    for name,rows in results.items():
        for r in rows:
            r.update(name=name,w=folds[name]['w'])
            grid.append({k:v for k,v in r.items() if k not in ('audit','drift')}|r['audit']['by_venue']|
                        dict(max_drift=r['audit']['max_drift'],guard=r['audit']['passed']))
    pd.DataFrame(grid).to_csv(ROOT/'grid.csv',index=False)
    def priority(r):
        a=x[r['name']][-596:]
        return select(a,z,align(a,z,r['alpha'])[0],r['gamma'],r['k'])
    def finalist(rows):
        r=max(rows,key=key)
        return dict(r,**boundary(z['test_ids'],priority(r),refs))
    cells={k:finalist(rows) for k,rows in results.items()}
    families={k:finalist([r for n,r in cells.items() if n.startswith(k)]) for k in 'ABCD'}
    for k,r in families.items(): print(k,r['name'],r['passed'],r['mean'],r['audit'],flush=True)
    (ROOT/'comparison.json').write_text(json.dumps(families,indent=2))
    best=max(families.values(),key=key)
    if not best['passed']: raise ValueError('No eligible model')
    pr=priority(best)
    for r in [*cells.values(),*families.values()]:
        other=priority(r)
        r.update(flips_ld4=int(((other>0)!=(pr>0)).sum()),rho_ld4=float(spearmanr(other,pr).statistic))
    k_alt=finalist([r for r in results[best['name']] if r['k']!=best['k'] and r['gamma']==best['gamma'] and r['alpha']==best['alpha']])
    k_alt['flips_ld4']=int(((priority(k_alt)>0)!=(pr>0)).sum())
    chosen=x[best['name']]
    buf=serialize(z['test_ids'],pr)
    if LOCK.exists() and LOCK.read_bytes()!=buf: raise ValueError('Lock mismatch')
    raw={k:z[k] for k in META+['dual','unified','orig','clean','s21','s21h','drop','s21_author','s21h_author']}
    np.savez_compressed(PRED,**raw,**x,oof=chosen[:-596],test=chosen[-596:],priority=pr)
    baseline={}
    for name,p in refs.items():
        a=audit(z,p,dict(d=provenance.get(name,{}).get('drift',0)))
        baseline[name]=dict(by_venue=a['by_venue'],**boundary(z['test_ids'],p,refs))
    summary=dict(best=best,families=families,cells=cells,k_alt=k_alt,folds=folds,history=baseline,
        overall=z['overall'],targets=z['targets'],worlds=provenance,pairs=pairs,sha256=digest(buf),
        bundle_sha256=digest(PRED.read_bytes()),zero_llm=True,api_calls=0,gpu_training=False,
        single_best_submission_only=True,delta_oof=max(r['delta_oof'] for a in folds.values() for r in a['folds']),
        non_lpnmr_max_abs_diff=max(r['non_lpnmr_max_abs_diff'] for a in folds.values() for r in a['folds']),
        rows=len(grid),eligible=sum(r['passed'] for r in grid),
        sources={k:scores(z[k][:1781],z['y_ge']) for k in raw if z[k].ndim==2})
    SUMMARY.write_text(json.dumps(summary,indent=2))
    replay()
if __name__=='__main__': main()
