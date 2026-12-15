"""Aggregate indexed WP1 predictions, evaluate strict baselines and enumerate every policy."""
import json
import numpy as np
from scipy.special import softmax
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from src.session23.data import splits
from src.session23.decision import evaluate
from .inputs import MODELS,ROOT,SOURCES,SEVEN,p7,scores
from .fusion import DUAL,UNIFIED,HALF,LATE,run,partitions,CAP
from .decision import sweep,value

def simple(x,z):
    y=z['y_ge']
    s=evaluate(y,x[:,0],x[:,1],z['force_zero_ge'],trials=1000)
    return dict(**s,**scores(x,y))

def foldset(z,n,prefix,seed):
    files=[MODELS/f'{n}_{prefix}{j}_{seed}.npz' for j in range(5)]
    if not all(f.exists() for f in files): return None
    old=list(splits())
    out=np.zeros((len(z['y_ge'])+596,7))
    seen=np.zeros(len(z['y_ge']),int)
    pairs=list(partitions(z))
    with np.load('artifacts/session23_ld1/splits_10fold_v23.npz') as index:
        for j,f in enumerate(files):
            with np.load(f) as data:
                v=data['va']
                if prefix=='pair':
                    tr=np.intersect1d(old[2*j][1],old[2*j+1][1])
                    va=np.union1d(old[2*j][2],old[2*j+1][2])
                else:
                    _,tr,va=old[10+j]
                assert np.array_equal(data['tr'],tr) and np.array_equal(v,va)
                assert np.array_equal(data['ids'],np.r_[index['train_ids'][v],z['test_ids']])
                ix=np.searchsorted(z['ids_ge'],index['train_ids'][v])
                if prefix=='pair': assert np.array_equal(ix,pairs[j][1])
                seen[ix]+=1
                out[ix]=data['pred'][:len(v)]
                out[-596:]+=data['pred'][len(v):]/5
    assert (seen==1).all() and np.allclose(out[:,2:].sum(1),1.,atol=1.e-6)
    return out

def encoder_summary(z):
    admitted={}
    author={}
    ledger={}
    for name in ['ce','bge','specter']:
        entries=[json.loads(str(np.load(f)['info'])) for f in sorted(MODELS.glob(f'{name}_*.npz'))]
        if not entries: continue
        pilot=next(row for row in entries if row['key']=='pair0' and row['seed']==42)
        info=dict(pilot=pilot['auc'],wall=sum(row['seconds'] for row in entries),
                  peak=max(row['peak_gib'] for row in entries),jobs=entries,admitted=False)
        versions={}
        for seed in [42,1042]:
            pred=foldset(z,name,'pair',seed)
            if pred is not None: versions[seed]=pred
        info['seeds']={str(seed):simple(a[:-596],z) for seed,a in versions.items()}
        if versions:
            x=np.mean(list(versions.values()),axis=0)
            info['full']=simple(x[:-596],z)
            info['admitted']=bool(info['full']['auc']>=.785 and info['pilot']>=.780)
            if info['admitted']: admitted[name]=x
            a=foldset(z,name,'l2t',42)
            if a is not None:
                info['author']=simple(a[:-596],z)
                if info['admitted']: author[name]=a[:-596]
            np.savez_compressed(MODELS/f'full_{name}.npz',ids_ge=z['ids_ge'],test_ids=z['test_ids'],
                oof=x[:-596],test=x[-596:],**({} if a is None else {'author':a[:-596]}))
        info['decision']='admitted' if info['admitted'] else ('below pilot threshold' if pilot['auc']<.780
                          else 'below full threshold' if versions else 'not completed')
        ledger[name]=info
    return admitted,author,ledger

def strict(z,ft,author):
    # Fixed equal logits. Each component was refit without BOTH halves of
    # the outer validation pair. No mixed-fold input or fitted layer here.
    def pool(rows):
        return p7(softmax(np.mean([np.log(x[:,2:].clip(min=1.e-6)) for x in rows],axis=0),axis=1))
    values={'clean10_'+h:z[h][:-596] for h in ['dual','unified']}
    values.update({'author_'+h:z['author_'+h] for h in ['dual','unified']})
    with np.load(ROOT/'paired/paired_oof.npz') as p:
        assert np.array_equal(p['ids'],z['ids_ge'])
        values['paired_dual']=p['dual']
        values['paired_unified']=p['unified']
        values['paired_base']=pool([p['dual'],p['unified']])
        if ft:
            values['S24_strict_clean']=pool([p['dual'],p['unified'],*[x[:-596] for x in ft.values()]])
    values['author_base']=pool([z['author_dual'],z['author_unified']])
    if author:
        values['author_plus']=pool([z['author_dual'],z['author_unified'],*author.values()])
    diag={k:simple(x,z) for k,x in values.items()}
    return values,diag

def expand(z,outputs,audit,control=None):
    # Global regularization towards independent S23 stacks. Every model uses
    # one common weight across all papers. No conditional venue or ID edits.
    results=dict(outputs)
    shares={}
    for k in outputs:
        layer=k.split('__')[1]
        shares[k]=max(max(m['max_share'],m.get('inner_max',0.)) for m in audit[layer]['folds'])
    for label,share in [('clean',.35),('mixed',.07)]:
        for fraction in ([.10,.15,.20,.25,.30] if label=='clean' else [.25,.40,.55,.70,.80]):
            suffix=f'__{label}{round(fraction*100)}'
            for model,h in [(DUAL,'dual'),(UNIFIED,'unified'),(HALF,'half')]:
                key=model+'__stage1'
                cost=(1-fraction)*shares[key]+fraction*share
                if cost>CAP: continue
                targets=['dual','unified'] if h=='half' else [h]
                prior=np.mean([np.log(z[('mixed_' if label=='mixed' else '')+a][:,2:].clip(min=1.e-6))
                               for a in targets],axis=0)
                c=softmax((1-fraction)*np.log(outputs[key][:,2:])+fraction*prior,axis=1)
                results[key+suffix]=p7(c)
                shares[key+suffix]=cost
    if control is not None:
        # Average the full and ablated fits to vary reliance on WP1.
        # The independent, previously locked five-class prior regularizes
        # both heads. All weights are constant across IDs and venues.
        reference,reference_audit=control
        control_share=max(max(r['max_share'],r['inner_max']) for r in reference_audit['stage1']['folds'])
        for arch in (DUAL,UNIFIED,HALF):
            key=arch+'__stage1'
            for weight in [.25,.50]:
                pooled=weight*np.log(outputs[key][:,2:])+(1-weight)*np.log(reference[key][:,2:])
                bound=weight*shares[key]+(1-weight)*control_share
                for alias,head,share,grid0 in [('C','unified',.35,[.15,.20,.25]),
                                                ('M','mixed_unified',.07,[.40,.50,.60])]:
                    base=np.log(z[head][:,2:].clip(min=1.e-6))
                    for frac in grid0:
                        candidate=f'{key}__F{round(weight*100)}{alias}{round(frac*100)}'
                        cost=(1-frac)*bound+frac*share
                        if cost>CAP: continue
                        results[candidate]=p7(softmax((1-frac)*pooled+frac*base,axis=1))
                        shares[candidate]=cost
    return results,shares

def grid(z,results,prior,prior_test):
    def job(k):
        x=results[k]
        rows=sweep(x[:-596],x[-596:],z,z['sigma'],prior,prior_test)
        valid=[r for r in rows if r['guards'] and r['improved']]
        best=max(valid or rows,key=value)
        print(k,'eligible',len(valid),*[round(best[s],6) for s in ['auc','cond','cal_ll','mean','score']],
              best['ranks'],flush=True)
        return k,rows
    with threadpool_limits(1),ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(job,results))

def benchmark(z,ft,name):
    out,audit,prior,test=run(z,ft)
    control=None
    if ft:
        with np.load(ROOT/'control_meta.npz') as old:
            control=({k:old[k] for k in out},json.loads((ROOT/'control_grid.json').read_bytes())['audit'])
    results,shares=expand(z,out,audit,control)
    grid_rows=grid(z,results,prior,test)
    np.savez_compressed(ROOT/f'{name}_meta.npz',**results,prior=prior,prior_test=test)
    record=dict(audit=audit,shares=shares,grid=grid_rows)
    (ROOT/f'{name}_grid.json').write_text(json.dumps(record,allow_nan=False))
    return record

if __name__=='__main__':
    z=dict(np.load(SOURCES))
    benchmark(z,{},'control')
