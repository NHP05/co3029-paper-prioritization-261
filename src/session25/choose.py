"""Apply the same 1,000 paired draws to all 64 policies, including controls."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from src.session24.decision import value,prepared,metrics
from src.session24.inputs import scores,LEGEND
from .data import load,prepare
from .fusion import A,B,D,PILLARS
from .pipeline import (ROOT,SUMMARY,PRED,ARCH,ARCHIVES,LOCK,config,verify,
                       digest,serialize,export,audit,replay)

MINIMUM=dict(auc=.8352210778969165,cond=.6006846736564996,cal_ll=1.1223960674698021,mean=.63068)

def passes(row):
    return all(row[k]<v if k=='cal_ll' else row[k]>v for k,v in MINIMUM.items())

def policies(z,arr):
    cfg=config()
    x=arr[:-596]
    y=z['y_ge']
    common=scores(x,y)
    p,mu,blocked,_,truth,delta=prepared(x,y,z['force_zero_ge'],np.zeros(len(y)),
                                       z['venue_ge'],z['prior'],cfg['trials'])
    base=logit(p.clip(1e-8,1-1e-8))
    rows=[]
    for gamma in cfg['gamma']:
        for alpha in cfg['alpha']:
            gate=expit(base+alpha*delta)
            utility=np.where(blocked,-np.inf,mu+gamma*gate)
            order=np.argsort(np.argsort(-utility,axis=1,kind='stable'),axis=1)
            for k in range(325,333):
                row=dict(**common,**metrics(order<k,truth),gamma=gamma,alpha=alpha,k=k)
                row.update(score=value(row),beats=passes(row),audit=audit(z,export(z,arr[-596:],row)))
                rows.append(row)
    return rows

def consensus(z,pr):
    ids=z['test_ids']
    kept=pr>0
    result={}
    masks=[]
    for label,file in zip(['S23','S16H'],list(ARCHIVES)[1:]):
        frame=pd.read_csv(ARCH/file)
        assert np.array_equal(ids,frame.id)
        m=frame.priority.values>0
        masks.append(m)
        result[label]=dict(added=ids[kept&~m].tolist(),dropped=ids[m&~kept].tolist(),
                           flips=int((kept!=m).sum()),rho=float(spearmanr(pr,frame.priority).statistic))
    a,b=masks
    return dict(**result,broke_both_drop=ids[kept&~a&~b].tolist(),broke_both_keep=ids[~kept&a&b].tolist())

def weights(log,key):
    name=key.removesuffix('_unified')
    w=np.array([r[name] for r in log])
    if name.startswith('D'):
        floor=w[:,0]*(.15 if name in ('D','D_reference') else .12)+w[:,1]*.20
    elif name.startswith('C12') or name in ('C_nested','C_specter'):
        floor=w[:,2]
    elif name.startswith('C'):
        floor=np.full(5,.15)
    else:
        floor=w[:,2]
    assert floor.min()>=.12-1e-12
    return dict(weights=w.mean(0).tolist(),clean_min=float(floor.min()))

def read(name,z):
    with np.load(ROOT/(name+'.npz')) as f:
        for k in ('prior','prior_test'):
            assert np.array_equal(z.setdefault(k,f[k]),f[k])
        if name!='no_s25_ft': assert np.array_equal(z[name],f['source'])
        return {k:f[k] for k in f.files if k not in ('prior','prior_test','source')}

def choose():
    z=load()
    verify(z)
    training=prepare(z)
    log=json.loads((ROOT/'science.json').read_bytes())
    assert all(r['inner_oof_temp'] and r['delta_oof']==r['non_lpnmr_max_abs_diff']==0 for r in log)
    actual=read('science',z)
    drop=read('no_s25_ft',z)
    old=read('control',z)
    single=read('specter_only',z)
    single_log=json.loads((ROOT/'specter_only.json').read_bytes())
    assert all(r['inner_oof_temp'] and r['delta_oof']==r['non_lpnmr_max_abs_diff']==0 for r in single_log)
    actual['C_specter']=single['C_nested']
    drop['C_specter']=drop['C_nested']
    old['C_specter']=drop['C_nested']
    for row,src in zip(log,single_log):
        row['C_specter']=src['C_nested']
    # Exact removal leaves the admitted companion if any, or 25% focal renormalized to 100%.
    use_control=training['include_focal'] or sum(r['admitted'] for r in training['models'].values())>1
    groups={'science':actual,'drop':drop,'old':old}
    tasks=[(g,k,x) for g,data in groups.items() for k,x in data.items()]
    def task(job):
        g,k,x=job
        return (g,k),policies(z,x)
    with threadpool_limits(1),ThreadPoolExecutor(3) as pool:
        results=dict(pool.map(task,tasks))
    finalists={}
    candidates=[]
    grid=[]
    for key,x in actual.items():
        eligible=[]
        rows=results['science',key]
        for i,r in enumerate(rows):
            r.update(model=key,**weights(log,key))
            if not key.endswith('_reference'):
                base=results['drop',key][i]
                matched=results['old' if use_control else 'drop',key][i]
                r.update(net=r['score']-base['score'],mean_gain=r['mean']-base['mean'],
                         specter_net=r['score']-matched['score'],specter_mean=r['mean']-matched['mean'])
                if (key!='C_direct' and r['audit']['passed'] and r['beats']
                        and min(r['net'],r['mean_gain'],r['specter_net'])>0):
                    eligible.append(r)
            grid.append({k:v for k,v in r.items() if k!='audit'}|dict(passed=r['audit']['passed']))
        best=max(eligible or [r for r in rows if r['audit']['passed']] or rows,key=lambda r:r['score'])
        if eligible: candidates.append(best)
        b=dict(best,eligible=bool(eligible),boundary=consensus(z,export(z,x[-596:],best)))
        if not key.endswith('_reference'):
            idx=rows.index(best)
            b['drop']=results['drop',key][idx]
            b['old']=results['old',key][idx]
            b['no_s25_ft']=b['drop']
            b['no_specter']=b['old'] if use_control else b['drop']
        finalists[key]=b
        print(key,b['eligible'],*(round(b[k],6) for k in ('auc','cond','mean','p10','cal_ll')),
              b.get('net'),b['audit']['ranks'],flush=True)
    pd.DataFrame(grid).to_csv(ROOT/'grid.csv',index=False)
    (ROOT/'comparison.json').write_text(json.dumps(finalists,indent=2))
    if not candidates: raise ValueError('No qualifying policy. No publication.')
    best=max(candidates,key=lambda b:b['score'])
    key=best['model']
    pr=export(z,actual[key][-596:],best)
    data=serialize(z['test_ids'],pr)
    if LOCK.exists() and LOCK.read_bytes()!=data: raise ValueError('Cannot replace lock')
    for k,b in finalists.items():
        other=export(z,actual[k][-596:],b)
        b.update(flips_vs_best=int(((other>0)!=(pr>0)).sum()),rho_vs_best=float(spearmanr(other,pr).statistic))
    store={k:z[k] for k in ('ids_ge','test_ids','y_ge','venue_ge','venue_test','force_zero_ge',
                              'force_zero_test','prior','prior_test','science','specter_only','paired_new','author_new',
                              'paired_base','author_base','paired_base_new','author_base_new')}
    store.update({k:v for k,v in z.items() if k.startswith(('paired_','author_'))})
    np.savez_compressed(PRED,**store,oof=actual[key][:-596],test=actual[key][-596:],priority=pr,
            **{g+'_'+k:x for g,group in groups.items() for k,x in group.items()})
    summary=dict(session=25,single_best_submission_only=True,zero_llm=True,api_calls=0,legacy_stage2_gbdt=0,
                 pillars=PILLARS,legacy=LEGEND[:5],tabular=LEGEND[5:-1],training=training,folds=log,specter_folds=single_log,
                 grids=dict(A=len(A),B=len(B),D=len(D),policies=64,trials=1000),delta_oof=max(r['delta_oof'] for r in log),
                 non_lpnmr_max_abs_diff=max(r['non_lpnmr_max_abs_diff'] for r in log),
                 best=best,comparison=finalists,sha256=digest(data),bundle_sha256=digest(PRED.read_bytes()))
    SUMMARY.write_text(json.dumps(summary,indent=2))
    replay()

if __name__=='__main__': choose()
