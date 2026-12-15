"""Refit the S23 stack with BOTH adjacent validation folds withheld.
Run as a separate process so all generated files go into the dedicated S24 cache.
"""
import sys
import os
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .llrd import ROOT,paired,records
from src.session23 import features,train,contrast,meta

def run(job):
    d=records()
    directory=ROOT/'paired'
    (directory/'models').mkdir(parents=True,exist_ok=True)
    def folds():
        for key,(tr,va) in paired(d).items():
            if key.startswith('pair'):
                yield key,tr,va
    for mod in [features,train,contrast,meta]:
        mod.OUT=directory
        mod.splits=folds
        if hasattr(mod,'ROOT'): mod.ROOT=directory/'models'
    if job=='cpu':
        os.environ.setdefault('S23_JOBS','4')
        if not all((directory/f'dm_v23_{k}.npz').exists() for k,_,_ in folds()):
            features.run()
        train.run(['lgbm','cat','hist','kernel'],cpu=True)
        contrast.run()
    elif job in ('gpu','laptop'):
        train.run(['neural','tabicl'],cpu=job=='laptop')
    elif job=='stack':
        ge=np.flatnonzero(d.Label.notna() & (d.id>=713))
        out={a:np.zeros((len(ge),7)) for a in ['dual','unified']}
        audit={}
        with threadpool_limits(1):
            for k,t,v in folds():
                pred,info,_=meta.stack(d,(k,t,v),train.FAMILIES+['contrast'])
                audit[k]=info
                for a in out: out[a][np.searchsorted(ge,v)]=pred[a][:len(v)]
        np.savez(directory/'paired_oof.npz',**out,ids=d.id.values[ge])
        (directory/'audit.json').write_text(json.dumps(audit,indent=2))
    else:
        raise ValueError(job)

if __name__=='__main__':
    run(sys.argv[1])
