"""CPU-only prior alignment, audits and replay."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from src.session25.pipeline import audit as previous, LIVE,ARCH,serialize,digest
from .data import ROOT,archives,VENUES,HASH,FILES
from pathlib import Path
import yaml
SUMMARY=ROOT/'ensemble_summary_s26.json'
PRED=ROOT/'oof_and_test_predictions_s26.npz'
LOCK=ARCH/'session26_ld4_final.csv'
CONFIG=Path('configs/session26_ld4.yaml')
GAMMA=[0.,.2,.35,.5,.628]
ALPHA=[0.,.25,.35,.5]

def offsets(p,v,target,overall):
    def solve(x,b):
        l=logit(x.clip(1e-8,1-1e-8))
        return brentq(lambda d:expit(l+d).mean()-b,-20,20)
    global_d=min(0.,solve(p,overall))
    local=np.zeros(len(p))
    for k in VENUES:
        m=v==k
        local[m]=solve(p[m],target[k])
    return global_d,local

def align(x,z,alpha,ds=None):
    p=x[:,0]
    v=z['venue_test']
    g,d=ds if ds is not None else offsets(p,v,z['targets'],z['overall'])
    gate=expit(logit(p.clip(1e-8,1-1e-8))+(1-alpha)*g+alpha*d)
    drift={k:float(100*(gate[v==k].mean()-z['targets'][k])) for k in VENUES}
    return gate,drift

def select(x,z,gate,gamma,k):
    utility=gate*(x[:,1]+gamma)
    idx=np.argsort(-np.where(z['force_zero_test'],-np.inf,utility),kind='stable')[:k]
    pr=np.zeros(len(x))
    pr[idx]=10*x[idx,0]*x[idx,1]
    return pr

def audit(z,pr,drift):
    a=previous(z,pr)
    c=a['by_venue']
    a['max_drift']=max(map(abs,drift.values()))
    a['guards'].update(cav_count=96<=c['cav']<=102,lics=73<=c['lics']<=78,
        count=325<=a['kept']<=331,prior=a['max_drift']<=1.25)
    a['passed']=all(a['guards'].values())
    return a

def replay():
    s=json.loads(SUMMARY.read_bytes())
    b=s['best']
    assert digest(PRED.read_bytes())==s['bundle_sha256']
    with np.load(PRED) as f:
        z={k:f[k] for k in ('venue_test','test_ids','force_zero_test','test')}
    z.update(targets=s['targets'],overall=s['overall'])
    ids=z['test_ids']
    archives(ids)
    assert np.array_equal(ids,pd.read_csv('data/raw/Submission.csv').id)
    gate,d=align(z['test'],z,b['alpha'])
    pr=select(z['test'],z,gate,b['gamma'],b['k'])
    assert audit(z,pr,d)['passed']
    buf=serialize(ids,pr)
    if digest(buf)!=s['sha256']: raise ValueError('Replay mismatch')
    if LOCK.exists() and LOCK.read_bytes()!=buf: raise ValueError('Immutable archive')
    if not LOCK.exists():
        with LOCK.open('xb') as f: f.write(buf)
        LOCK.chmod(0o444)
    if LIVE.exists() and digest(LIVE.read_bytes()) not in [HASH[FILES['S25']],s['sha256']]:
        raise ValueError('Unexpected current file')
    tmp=LIVE.with_suffix('.tmp')
    tmp.write_bytes(buf)
    tmp.replace(LIVE)
    print('CPU replay',digest(LIVE.read_bytes()))

def run(args):
    cfg=yaml.safe_load(CONFIG.read_bytes())
    assert cfg['single_best_submission_only'] and cfg['gamma']==GAMMA and cfg['alpha']==ALPHA
    if args.mode=='evaluate': replay()
    elif args.mode=='full':
        import subprocess,sys
        for m in ['recover','fusion','choose']:
            subprocess.run([sys.executable,'-m','src.session26.'+m],check=True)
    else: raise ValueError(args.mode)
    return 0
