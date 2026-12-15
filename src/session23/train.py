"""Fit nested two-head models and save indexed inner, outer and test predictions."""
import time
import sys
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .data import records, OUT, TEST, N, splits, device, clear
from . import learners as ml

ROOT = OUT/'models'
FAMILIES = ['lgbm','hist','cat','kernel','neural','tabicl']
SEEDS = {'lgbm':5,'hist':5,'cat':1,'kernel':1,'neural':10,'tabicl':1}

def select(X,y,k):
    z = StandardScaler().fit_transform(X).clip(-4,4)
    b = y>1
    corr = np.abs(z.T@(b-b.mean()))/len(b)+np.abs(z[b].T@(y[b]-y[b].mean()))/b.sum()*.35
    order = (-corr).argsort()
    gram = z.T@z
    norms = np.sqrt(gram.diagonal().clip(.0001))
    gram /= norms[:,None]*norms[None,:]
    keep = []
    for i in order:
        if gram[i,i]<.1 or (keep and np.abs(gram[i,keep]).max()>.963): continue
        keep.append(i)
        if len(keep)==k: break
    return np.array(keep)

def fusion(x,cols,stage):
    # Nine cross-fitted linear readouts of the frozen encoder spaces.
    probes = [np.flatnonzero(np.char.endswith(cols,h)) for h in ['worthlogit','gainridge','gainlogit']]
    idx = np.concatenate(probes)
    base = np.delete(x,idx,axis=1)
    if stage==1: return base
    features = [base,x[:,idx]]
    for ix in probes:
        z = x[:,ix]
        features.extend([z.mean(1,keepdims=True),z.std(1,keepdims=True),np.ptp(z,axis=1,keepdims=True)])
    return np.column_stack(features)

def fit(family,x,t,q,d,gram,cats,dev,outer):
    ids = d.id.values
    venue = d.venue.values
    labels = d.Label.fillna(0).to_numpy(int)
    x = x[:,select(x[t],labels[t],120 if family in ('tabicl','cat') else 205)]
    reps = SEEDS[family] if outer else (2 if family=='neural' else 1)
    result = []
    for j in range(reps):
        seed = 42+j*1000
        rng = np.random.default_rng(seed)
        a = rng.permutation(t)
        y = labels[a]
        w = np.where(ids[a]<713,.5,1.)
        X,T = x[a],x[q]
        if family=='lgbm':
            pred = ml.light(X,y,w,T,seed)
            # Independent domain route. Keep global results for the ablation.
            main = ids[a]>=713
            use = np.isin(venue[q],['cav','lics'])
            alt = pred.copy()
            alt[use] = ml.light(X[main],y[main],w[main],T[use],seed)
            expert = alt.copy()
            for v in ['cav','lics']:
                m,r = venue[a]==v,venue[q]==v
                if r.any() and m.sum()>80 and len(np.unique(y[m]))==5:
                    expert[r] = ml.light(X[m],y[m],w[m],T[r],seed)
            pred = np.stack([pred,alt,expert])
        elif family=='hist': pred = ml.hist(X,y,w,T,seed)
        elif family=='cat': pred = ml.cat(X,y,w,T,seed,(cats[a],cats[q]))
        elif family=='kernel':
            pred = ml.kernel(X,y,w,T,(gram[np.ix_(a,a)],gram[np.ix_(q,a)]))
        elif family=='tabicl': pred = ml.tabicl(X,y,T,seed,dev,16 if outer else 4)
        elif family=='neural': pred = ml.neural(X,y,w,T,seed,dev)
        else: raise ValueError(family)
        result.append(pred)
    return np.mean(result,axis=0)

def shrink(inner,outer,d,tr,q):
    # Choose residual strength per venue on inner predictions only.
    from sklearn.metrics import log_loss
    y = d.Label.values[tr]
    v = d.venue.values
    diag = {}
    a,b = inner[1].copy(),outer[1].copy()
    for venue in ['lics','cav']:
        ix = v[tr]==venue
        iq = v[q]==venue
        def ll(p): return log_loss(y[ix]>1,p[ix,0])
        score = {s:ll((1-s)*a+s*inner[2])+.02*s*s for s in [0,.1,.2,.35]}
        k = min(score,key=score.get)
        diag[venue] = [ll(inner[0]),ll(inner[1]),k]
        a[ix] += k*(inner[2,ix]-a[ix])
        b[iq] += k*(outer[2,iq]-b[iq])
    return a,b,list(diag.values())

def train_fold(d,fold,family,stage,dev):
    name,tr,va = fold
    path = ROOT/f'{name}_{family}_{stage}.npz'
    if path.exists(): return
    start = time.monotonic()
    z = np.load(OUT/f'dm_v23_{name}.npz')
    assert z['delta']==0 and np.array_equal(tr,z['tr']) and np.array_equal(va,z['va'])
    gram = np.load(OUT/'kernel.npy',mmap_mode='r')
    cats = np.column_stack([pd.factorize(d[k])[0] for k in ['venue','sub_venue_cat','official_section_name',
        'arxiv_primary_cat','page_bucket_cat','oa_type_cat']])
    q = np.r_[va,TEST]
    cols = z['cols']
    nested,part = z['nested'],z['part']
    inner = np.zeros((3,len(tr),7) if family=='lgbm' else (len(tr),7))
    for i in range(5):
        valid = part[tr]==i
        x = fusion(nested[i],cols,stage)
        inner[...,valid,:] = fit(family,x,tr[~valid],tr[valid],d,gram,cats,dev,False)
    outer = fit(family,fusion(z['x'],cols,stage),tr,q,d,gram,cats,dev,True)
    diag = []
    if family=='lgbm':
        inner,outer,diag = shrink(inner,outer,d,tr,q)
    assert np.isfinite(outer).all() and np.isfinite(inner).all()
    assert np.allclose(inner[:,2:].sum(1),1.,atol=1e-5)
    auc = roc_auc_score(d.Label.values[va]>1,outer[:len(va),0])
    seconds = time.monotonic()-start
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp,tr=tr,va=va,inner=inner,pred=outer,seconds=seconds,route=diag)
    tmp.replace(path)
    print(name,family,stage,'AUC',round(auc,5),'s',round(seconds,1),flush=True)
    if family in ('neural','tabicl'): clear()

def run(families=FAMILIES,cpu=False,wait=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    d = records()
    gpu = bool({'neural','tabicl'}.intersection(families))
    dev = None
    if gpu:
        import torch
        torch.set_num_threads(2)
        dev = device(cpu)
    n = 1 if gpu else int(os.getenv('S23_JOBS','3'))
    with threadpool_limits(1),ThreadPoolExecutor(max_workers=n) as pool:
        jobs = []
        for fold in splits():
            while wait and not (OUT/f'dm_v23_{fold[0]}.npz').exists():
                for job in jobs:
                    if job.done(): job.result()
                time.sleep(10)
            for family in families:
                for stage in [1,2]:
                    jobs.append(pool.submit(train_fold,d,fold,family,stage,dev))
        for job in jobs: job.result()

if __name__=='__main__':
    run(sys.argv[1:] or FAMILIES,wait=bool(os.getenv('S23_WAIT')))
